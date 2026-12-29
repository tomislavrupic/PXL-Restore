"""V08 · Fundamental tracking, inter-partial attenuation and timbre transfer."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx, median_filter, uniform_filter1d as avg
from scipy.special import expit
sr = 48000
N = 3072
H = 384
F = 640
df = sr / N
f = (np.arange(F) * df).astype('f')
win = np.hanning(N + 1)[:-1].astype('f')


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


def smooth(x, s):
    return gf(x, s, axis=0)


def wide(x, s):
    return gf(x, s, axis=1)


def ft(x):
    return rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, (N // 2, N // 2), mode='reflect'), N)[::H] * win, workers=2)[:, :F] / N


def ola(z, n):
    y = np.zeros((len(z) - 1) * H + N, dtype='f')
    frames = irfft(z, n=N, workers=2) * win * (H * 8 / 3)
    for i in range(N // H):
        v = frames[i::N // H].ravel()
        y[i * H:i * H + len(v)] += v
    return y[N // 2:N // 2 + n]


def pitch(P):
    # whitened autocorrelation, then pick earliest strong near-tied peak
    p = P[:, :240] ** 0.67
    p[:, :4] = 0
    p /= wide(p, 14) ** 0.42 + 1e-10
    ac = irfft(p, n=N, workers=2)[:, :710].copy()
    ac /= ac[:, :1] + 1e-16
    ac = avg(ac, 3, axis=0)
    lags = np.arange(139, 691)
    a = ac[:, 139:691] * (1 + 0.00025 * (lags - 160))
    pk = mx(a, size=13, axis=1) == a
    # penalize transitory octave jumps and weak peaks at the search boundary
    score = np.where(pk, a - 0.00019 * (lags - 160) - 0.12 * (lags < 160) - 0.24 * (lags == 139), -4)
    prior = median_filter(lags[score.argmax(1)], size=7)
    score -= 0.105 * np.minimum(1, np.abs(np.log2(lags[None, :] / prior[:, None])) * 3)
    ix = score.argmax(1)
    per = lags[ix].astype('f')
    conf = ac[np.arange(len(p)), per.astype(int)]
    per = median_filter(per, 3)
    conf = np.minimum(conf, ac[np.arange(len(p)), per.astype(int)] + 0.04)
    return (sr / per, conf)


def estimate(raw, mid, curves):
    Y = ft(mid)
    Yp = abs(Y) ** 2
    B, L, R = [ft(a) for a in raw.T]
    P = [abs(z) ** 2 for z in [B, L, R]]
    lev = np.array([db(smooth(p[:, 9:310].sum(1), 2.4)) for p in P])
    choice = expit((lev[1] - lev[2]) / 2.2)
    near = choice[:, None] * P[1] + (1 - choice[:, None]) * P[2]
    other = (1 - choice[:, None]) * P[1] + choice[:, None] * P[2]
    freq, confidence = pitch(Yp)
    voiced = expit((confidence - 0.42) * 20) * expit((np.maximum(lev[1], lev[2]) + 47) * 0.76) * expit((abs(lev[1] - lev[2]) - 3.5) * 0.8)
    voiced = smooth(voiced, 1.35)[:, None]
    # tapered windows around partials, wider on higher partials or uncertain trajectories
    freq = freq[:, None]
    dist = np.abs(f - np.maximum(1, np.rint(f / freq)) * freq)
    width = np.minimum(freq * 0.27, 19 + f * 0.009)
    harm = np.exp(-0.5 * (dist / width) ** 2)
    ratio = db(smooth(wide(near, 0.8), 1.4)) - db(smooth(wide(other, 0.8), 1.4))
    # spectral contrast protects peaks that do not follow this F0
    contrast = db(Yp) - db(wide(Yp, 4.5))
    shield = np.maximum(expit((contrast + 1) * 0.95), expit((ratio - 10) * 0.62))
    shield = np.maximum(shield, 0.77 * mx(shield, 3, axis=0))
    gap = (1 - harm) ** 1.4 * (1 - 0.95 * shield)
    band = np.interp(f, [0, 60, 120, 300, 1700, 3100, 4800, 6200], [0, 0, 0.64, 1, 1, 0.65, 0.26, 0]).astype('f')
    clean = -12.0 * smooth(wide(gap, 0.58), 0.9) * band * voiced
    # fit boom envelope at phase-consistent voice partials. Keep the lav phase
    ref = choice[:, None] * L + (1 - choice[:, None]) * R
    v = avg(abs(ref) ** 2, 9, axis=0)
    u = avg(P[0], 9, axis=0)
    cross = avg(B * ref.conj(), 9, axis=0)
    coherence = np.clip(abs(cross) ** 2 / (u * v + 1e-22), 0, 1)
    stable = expit((coherence - 0.73) * 17) * expit((ratio - 5) * 0.8)
    weights = stable * harm * voiced * expit((contrast - 0.25) * 1.25) * band
    # centre live transfer on the same voice to reject recorder level differences
    curve = choice[:, None] * curves[0] + (1 - choice[:, None]) * curves[1]
    rel = db(u) - db(v)
    center = (weights * (rel - curve)).sum(1) / (weights.sum(1) + 1e-08)
    local = np.clip(rel - curve - center[:, None], -6, 6)
    d = smooth(wide(weights, 1.6), 4)
    adj = smooth(wide(weights * local, 1.6), 4) / (d + 0.05)
    # smooth dynamic gain, restrict boosts to likely direct sound
    direct = expit((ratio - 4) * 0.75)
    active = smooth(direct, 2.4)
    # Fast local correction uses the measured boom/lav level relation only on
    # coherent partials with strong direct voice, after removal of broadband level.
    reliable = stable * expit((weights.sum(1, keepdims=True) - 3.2) * 1.3)
    # Local detail only for demonstrably close boom segments. At low SNR
    # lighting up a quiet partial can be driven by unrelated traffic.
    closeness = expit((smooth(lev[0] - np.maximum(lev[1], lev[2]), 15) + 8) * 1.8)
    link = smooth(expit((weights.sum(1) - 4) * 1.5), 10)
    link = np.clip((link - 0.15) * 2, 0, 1) * closeness * smooth(expit((lev[0] + 44) * 1.1), 6)
    localgain = link[:, None] * (0.23 * adj + 0.14 * reliable * local)
    # Opt for slow speaker-conditioned spectral colour, with safe direct partial support
    solid = smooth(expit((np.maximum(lev[1], lev[2]) + 47) * 0.85) * expit((abs(lev[1] - lev[2]) - 3.4) * 0.95), 3)[:, None]
    tone = (curve + localgain) * (0.75 + 0.25 * harm) * (0.66 * solid + 0.34 * voiced) * (0.78 * active + 0.22 * smooth(active, 4))
    tone = smooth(wide(tone, 0.7), 1.4)
    # no local level boost as a substitute for tone
    power = Yp[:, 6:335]
    change = db((power * 10 ** (tone[:, 6:335] / 10)).sum(1)) - db(power.sum(1))
    norm = smooth(change, 10)[:, None]
    tone = np.clip(tone - norm * active * (0.6 * solid + 0.4 * voiced), -4, 4)
    return (Y, clean, tone, np.column_stack([freq, confidence, voiced, choice, lev.T, weights.sum(1)]))


def process(raw, mid, curves):
    Y, clean, tone, diag = estimate(raw, mid, curves)
    return ([ola(Y * (10 ** (g / 20) - 1), len(mid)) for g in (clean, clean + tone)], diag)
