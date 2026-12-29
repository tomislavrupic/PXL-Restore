"""V06 · Local two-lav automixing and guarded stereo residual."""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx
from scipy.special import expit
from scipy.fft import irfft
sr = 48000
hop = 480
N = 1920
window = np.hanning(N).astype('f') ** 0.5
freq = np.arange(N // 2 + 1) * 25
edges = np.array([25, 75, 125, 175, 225, 300, 375, 450, 550, 650, 775, 925, 1100, 1300, 1550, 1800, 2150, 2500, 3000, 3600, 4200, 5000, 6000, 7200, 8800, 10500, 13000, 16000, 20000, 24025])
idx = edges // 25


def spec(x):
    return rfft(np.lib.stride_tricks.sliding_window_view(x, N)[::hop] * window, workers=2) / N


def bands(a):
    return np.add.reduceat(a, idx[:-1], axis=1)


def extract(raw):
    total = []
    for y in raw.T:
        a = np.pad(y, (N // 2, N // 2))
        out = []
        for k in range(0, len(y), hop * 2500):
            z = spec(a[k:k + hop * 2500 + N - hop])
            out.append(bands(abs(z) ** 2))
        total.append(np.concatenate(out))
    return np.stack(total)


def db(y):
    return 10 * np.log10(y + 1e-17)


def smooth(x, s):
    return gf(x, s, axis=1)


def rollq(x, sec, q):
    n = x.shape[1]
    step = 25
    z = np.pad(x, ((0, 0), (0, step - n % step), (0, 0)), mode='edge')
    z = z.reshape(2, -1, step, 26).mean(2)
    k = round(2 * sec)
    pool = np.lib.stride_tricks.sliding_window_view(np.pad(z, ((0, 0), (k, k), (0, 0)), mode='reflect'), 2 * k + 1, axis=1)
    return np.repeat(smooth(np.percentile(pool, q, axis=-1).astype('f'), 2), step, axis=1)[:, :n]


def expand(g):
    c = (edges[:26] + edges[1:27] - 25) / 2
    j = np.searchsorted(c, freq).clip(1, 25)
    a = np.clip((freq - c[j - 1]) / (c[j] - c[j - 1]), 0, 1).astype('f')
    return g[:, j - 1] * (1 - a) + g[:, j] * a


def ola(Z):
    frames = irfft(Z, workers=2) * window * (N / 2)
    y = np.zeros((len(Z) - 1) * hop + N, dtype='f')
    for i in range(4):
        f = frames[i::4].ravel()
        y[i * hop:i * hop + len(f)] += f
    return y
# Butterworth magnitude, 4th order. No shift.
hp = (1 / np.sqrt(1 + (76 / np.maximum(freq, 1)) ** 8)).astype('f')
hp[0] = 0


def predict_context(p):
    """Fit the V06 paired context regressor to the current take only."""
    from sklearn.neural_network import MLPRegressor
    from scipy.ndimage import uniform_filter1d as avg
    mu = db(p).mean((0, 1))
    v = (db(p) - mu) / 12
    nt = v.shape[1]
    ctx = avg(v, 9, axis=1)
    ix = np.arange(nt)
    mic = np.broadcast_to(np.array([-1, 1], dtype='f')[:, None, None], (2, nt, 1))
    X = np.concatenate((ctx[:, np.maximum(ix - 13, 0)], ctx[:, np.minimum(ix + 13, nt - 1)], mic, v[::-1], avg(v[::-1], 7, axis=1)), -1)
    X = X.reshape(2 * nt, -1)
    net = MLPRegressor(hidden_layer_sizes=(80, 48), batch_size=min(2 * nt, 512), alpha=0.01, learning_rate_init=0.003, random_state=41, max_iter=32, tol=6e-05, n_iter_no_change=4)
    net.fit(X, v.reshape(2 * nt, -1))
    return net.predict(X).reshape(v.shape) * 12 + mu


def render(x, predict=False):
    """Mix a pair of lavs into a protected centre with residual stereo ambience."""
    p = extract(x)[:, :, :26]
    pred = predict_context(p) if predict else smooth(db(p), 1.6)
    lv = db(p)
    env = smooth(lv, 1.6)
    floor = rollq(lv, 4, 15)
    # Infer far background from common energy. Limit influence from sustained vowels and changing mic colour.
    offset = np.clip(floor - floor[::-1], -3.5, 3.5)
    noise = np.minimum(floor, floor[::-1] + offset) + 1.5
    near = env - env[::-1] - offset * 0.5
    excess = env - noise
    delta = pred - noise
    # Prefer evidence for a voice near one lav. Broad common noise should follow both mics.
    w = np.clip((np.maximum(env, pred) - noise - 2) / 9, 0, 1)

    def voice(a):
        return a[:, :, 2:21]

    def vote(q):
        return np.sum(voice(w) * voice(np.clip(q, -14, 14)), axis=-1) / (voice(w).sum(-1) + 2)
    rank = vote(near) * 0.62 + vote(pred - pred[::-1] - offset * 0.5) * 0.38
    rank = rank[0] - rank[1]
    body = db(smooth(p[:, :, 3:21].sum(-1), 1.35))
    direct = np.clip(body[0] - body[1], -13, 13)
    evidence = expit((body.max(0) + 49) / 2.2)
    rank = 0.58 * rank + 0.92 * direct * evidence
    # Slow prior under weak evidence, fast handovers on direct speech
    dominance = gf(rank, 4.2) + 0.46 * gf(rank, 19) + 0.15 * gf(rank, 75)
    mix = gf(expit(dominance * 0.57 + direct * evidence * 0.43), 1.2)
    mix = np.stack((mix, 1 - mix))[:, :, None]
    # protect simultaneous speech where the other lav has its own strong local peak
    local = expit((near - 5.5) / 1.7) * expit((excess - 9) / 2)
    local = smooth(gf(local, 0.8, axis=2), 2)
    local = np.maximum(local, smooth(expit((lv - lv[::-1] - 6) / 1.45) * expit((lv - noise - 11) / 1.6), 1.45))
    mix = mix + (1 - mix) * local * 0.92
    mix = mix / np.sqrt(np.maximum(1, (mix ** 2).sum(0)))
    # Relative confidence of direct voice, with optional context prediction
    strength = np.maximum(excess * 0.64 + delta * 0.36, excess - 3.0)
    strength += np.minimum(1.9, np.maximum(0, body[:, :, None] + 49) * 0.18) * expit((near - 0.5) / 1.4)
    strength += np.clip((near - 2) * 0.34, -2.8, 2)
    # Protect tails, sibilants and brief attacks
    strength = np.maximum(strength, mx(strength, 7, axis=1) - 3)
    conf = expit((strength - 6.5) / 2.05)
    conf = np.maximum(conf, gf(conf, 1, axis=2) * 0.71)
    conf = smooth(conf, 1.5)
    conf = np.maximum(conf, expit((lv - noise - 13) / 1.55) * 0.94)
    amount = np.interp(edges[:26], [25, 100, 225, 1200, 4500, 6500, 10500], [11, 9, 8.7, 8.3, 7.5, 7, 6.5]).astype('f')
    cut = amount * (1 - conf)
    cut = 0.7 * cut + 0.3 * gf(cut, 0.8, axis=-1)
    cut = smooth(cut, 1.1)
    gain = 10 ** (-cut / 20)
    # Sheltered, real two-mic room difference. Keep direct voice centred.
    protection = np.maximum(conf[0], conf[1])
    side = (1 - protection) ** 1.6 * 0.174
    side *= np.interp(edges[:26], [25, 180, 450, 2000, 7000, 11000], [0, 0, 0.72, 1, 0.96, 0.5])
    out = np.zeros((len(x) + N, 2), 'f')
    for k in range(0, len(pred[0]), 1600):
        b = slice(k, k + 1600)
        m = mix[:, b] * gain[:, b]
        n = m.shape[1]
        l = k * hop - N // 2
        r = l + (n - 1) * hop + N
        z = np.pad(x[max(0, l):r], ((max(0, -l), max(0, r - len(x))), (0, 0)))
        u, v = [spec(i) for i in z.T]
        mid = hp * (expand(m[0]) * u + expand(m[1]) * v)
        sd = hp * expand(side[b]) * (u - v)
        for j, s in enumerate((mid, sd)):
            y = ola(s)
            out[k * hop:k * hop + len(y), j] += y
    mid, side = out[N // 2:N // 2 + len(x)].T
    return np.column_stack((mid + side, mid - side))
