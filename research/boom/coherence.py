"""V07 · Boom-guided correction to an existing dialogue centre."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as peak, uniform_filter1d as avg
from scipy.special import expit
sr = 48000
N = 3072
H = 384
F = 800
f = np.arange(F) * sr / N
win = np.sqrt(np.hanning(N + 1)[:-1]).astype('f')


def db(a):
    return 10 * np.log10(a + 1e-18)


def tm(a, s):
    return gf(a, s, axis=0)


def fq(a, s):
    return gf(a, s, axis=1)


def ft(a):
    return rfft(np.lib.stride_tricks.sliding_window_view(a, N)[::H] * win, workers=2)[:, :F] / N


def ola(z, n):
    y = np.zeros((len(z) - 1) * H + N, dtype='f')
    buf = irfft(z, n=N, workers=2) * win * (2 * H)
    for i in range(N // H):
        q = buf[i::N // H].ravel()
        y[i * H:i * H + len(q)] += q
    return y[N // 2:N // 2 + n]


def floor(P):
    # local lower decile of short mean power; every 64 ms
    n = P.shape[0]
    q = avg(P, 8, axis=0)[::8]
    u = np.lib.stride_tricks.sliding_window_view(np.pad(q, ((40, 40), (0, 0)), mode='reflect'), 81, axis=0)
    z = np.partition(u, 9, axis=2)[:, :, 9]
    return np.repeat(tm(fq(z, 1.3), 2.7) * 3.15, 8, 0)[:n]


def coh(z, w):
    t = avg(z * w.conj(), 9, axis=0)
    return abs(t) ** 2 / (avg(abs(z) ** 2, 9, axis=0) * avg(abs(w) ** 2, 9, axis=0) + 1e-24)


def filters(x, y, control=False):
    Z = [ft(np.pad(w, (N // 2, N // 2), mode='reflect')) for w in x.T]
    Y = ft(np.pad(y, (N // 2, N // 2), mode='reflect'))
    P = [abs(z) ** 2 for z in Z]
    A = [tm(p, 1.55) for p in P]
    B = [floor(p) for p in P]
    a, b, c = A
    # lav that carries most direct sound in each spectral area
    choice = expit((db(tm(fq(b, 2), 2)) - db(tm(fq(c, 2), 2))) / 1.65)
    target = choice * b + (1 - choice) * c
    ref = (1 - choice) * b + choice * c
    base = choice * B[1] + (1 - choice) * B[2]
    opp = (1 - choice) * B[1] + choice * B[2]
    # reference limited for mic colour, changes of speaker and low wind bursts
    comp = np.clip(base / np.maximum(opp, 1e-16), 0.55, 1.45)
    other = ref * comp
    delta = db(target) - db(other)
    ratio = db(target) - db(base)
    if control:
        amb = 0.68 * base + 0.32 * np.minimum(other, base * 5)
        cert = np.zeros_like(target)
    else:
        # compare short-window phase consistency with each ISO, allowing unknown delay/polarity
        cc = choice * coh(Z[1], Z[0]) + (1 - choice) * coh(Z[2], Z[0])
        cc = tm(fq(cc, 1.05), 1.45)
        cert = expit((cc - 0.65) * 13) * expit((ratio - 3) * 0.75)
        refboom = a * np.clip(base / np.maximum(B[0], 1e-16), 0.18, 2.8)
        # co-detected environmental motion, allow short changes beyond stationary reference
        moving = np.minimum(refboom, 1.8 * other + base * 0.4)
        amb = 0.22 * base + 0.12 * np.minimum(other, base * 7) + 0.66 * np.clip(moving, base * 0.12, base * 13)
        amb *= 1 - 0.62 * cert
        # detect spectral energy also present away from direct lapel
        common = expit((db(moving) - db(base) + 0.2) / 1.7) * expit((4 - delta) / 1.9) * (1 - cert)
        amb *= 1 + 2.2 * common
    if control:
        common = expit((db(other) - db(base) + 0.2) / 1.7) * expit((4 - delta) / 1.9)
    rel = db(target) - db(amb)
    # score is high where direct voice dominates
    score = 0.7 * rel + 0.3 * ratio + np.clip(0.32 * (delta - 3), -1.6, 2.6) + 3 * cert
    # conservative protection of consonants and short incursions
    width = tm(fq(target, 6), 1.35)
    pres = expit((db(width) - db(fq(base, 6)) - 5) * 0.68) * expit((db(width) - db(fq(other, 6)) - 3) * 0.65)
    short = db(np.maximum(P[1], P[2])) - db(base)
    protect = np.maximum(expit((score - 6.3) / 1.8), expit((short - 15) / 1.75))
    protect = np.maximum(protect, pres * np.interp(f, [0, 900, 2400, 4800, 9000], [0.1, 0.21, 0.53, 0.72, 0.85]).astype('f'))
    protect = np.maximum(protect, 0.67 * peak(protect, 5, axis=0))
    protect = np.maximum(protect, 0.58 * peak(protect, 3, axis=1))
    # Leave gaps alone. Engage on broader speech evidence with soft transitions
    act = expit((db(np.maximum(b, c)[:, 10:355].sum(1)) - db(np.minimum(B[1], B[2])[:, 10:355].sum(1)) - 6.4) / 1.65)
    act = gf(peak(act, 9), 4.5)
    cut = (1 - protect) * np.interp(f, [0, 50, 120, 220, 1200, 3600, 7200, 10500, 12480], [0, 7, 9, 10, 14, 12, 10, 7, 0]).astype('f')
    cut = 0.78 * fq(cut, 0.72) + 0.22 * fq(cut, 2.8)
    cut = tm(cut, 1.1) * act[:, None]
    # Keep the exact centres of partials and fast consonants after mask smoothing
    now = db(np.maximum(P[1], P[2])) - db(base)
    priority = np.maximum(now, 0.7 * now + 0.3 * ratio) + np.clip(0.4 * (delta - 1), -1, 2.5) - 5 * common
    edge = np.interp(f, [0, 80, 135, 280, 550, 1500, 3800, 7000], [8, 5, 3.5, 4, 6, 6.7, 6.3, 6.6]).astype('f')
    guard = expit((priority - edge) / 1.45)
    guard = np.maximum(guard, 0.64 * peak(guard, 3, axis=0))
    cut *= 1 - 0.96 * guard
    cut *= 1 + 0.26 * common
    filt = 10 ** (-cut / 20) - 1
    return (ola(Y * filt, len(y)), filt, act)
