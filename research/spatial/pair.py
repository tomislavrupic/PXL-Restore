"""Offline 48 kHz pair experiments. All arrays are float, samples last."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, gaussian_filter, uniform_filter1d, map_coordinates

RATE = 48000
N = 3072
HOP = N // 4
FREQ = np.fft.rfftfreq(N, 1/RATE)


def audio(data):
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < N or not np.isfinite(x).all():
        raise ValueError("Expected finite channels × samples with at least 3072 samples")
    return x


def curve(x, lo, hi):
    u = np.clip((x-lo)/(hi-lo), 0, 1)
    return u*u*(3-2*u)


def delay(pair, radius=240):
    """Signed GCC-PHAT peak in samples. Positive means the second mic trails."""
    x, y = audio(pair)
    if not 0 < radius < len(x)-1:
        raise ValueError("Choose a positive radius smaller than the block")
    n = 1 << (2*len(x)-1).bit_length()
    c = np.fft.rfft(y, n)*np.conj(np.fft.rfft(x, n))
    f = np.fft.rfftfreq(n, 1/RATE)
    c *= (f >= 350) & (f <= 4000)
    if not np.max(abs(c)):
        raise ValueError("No usable cross-spectrum")
    r = np.fft.irfft(c/(abs(c)+abs(c).max()*1e-6), n)
    search = np.arange(-radius, radius+1)
    i = search[np.argmax(abs(r[search]))]
    a, b, d = r[[i-1, i, i+1]]
    offset = np.clip(.5*(a-d)/(a-2*b+d+1e-20), -.5, .5)
    return float(i+offset), float(b)


def aligned_sum(pair, lag, trim):
    """Use a signed, fixed auxiliary trim calibrated on clean speech."""
    x, y = audio(pair)
    idx = np.arange(len(y))+lag
    aux = map_coordinates(y, [idx], order=3, mode="nearest")
    return np.where((idx >= 0) & (idx <= len(y)-1), .5*(x+trim*aux), x)


def tf(x):
    return signal.stft(x, fs=RATE, nperseg=N, noverlap=N-HOP)[2]


def smooth(x, sigma=1.5):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def history(p, q, h):
    blocked = np.pad(q-h[:, None]*p, ((0, 0), (3, 0)))
    return np.lib.stride_tricks.sliding_window_view(blocked, 4, axis=-1)


def compare(pair, speech, noise, validation):
    """Return alternative mono estimates from three disjoint calibration pairs."""
    near, far = audio(pair)
    a, b = tf(audio(speech))
    lag, _ = delay(speech)
    phase = np.exp(-2j*np.pi*FREQ*lag/RATE)
    power = smooth(np.mean(abs(a)**2, axis=1))
    ratio = smooth(np.mean(b*a.conj(), axis=1)*phase.conj())/(power+1e-11)
    h = phase * ratio/np.maximum(abs(ratio)/.55, 1)
    p, q = tf([near, far])
    x, y = tf(audio(noise))[:, :, 2:-2]
    u, v = tf(audio(validation))[:, :, 2:-2]

    # Diagonally loaded two-channel MVDR, limited auxiliary weight.
    aa = smooth(np.mean(abs(x)**2, axis=1), .95)
    bb = smooth(np.mean(abs(y)**2, axis=1), .95)
    c = smooth(np.mean(x*y.conj(), axis=1), .95)
    floor = .025*(aa+bb)+1e-12
    aa += floor
    bb += floor
    den = bb + aa*abs(h)**2 - 2*(c*h).real
    w = (-c+aa*h.conj())/np.maximum(den, 1e-12)
    w *= np.minimum(1, .98/(abs(w)+1e-10))*curve(FREQ, 1200, 360)
    beam_delta = w[:, None]*(q-h[:, None]*p)

    # Train NLMS only on background. The independent validation pair
    # determines which frequency bins can support subtraction.
    j = FREQ < 1250
    data = history(x[j], y[j], h[j])
    taps = np.zeros((j.sum(), 4), dtype=complex)
    for _ in range(2):
        for i in range(x.shape[1]):
            z = data[:, i]
            err = x[j, i] - (taps*z).sum(axis=1)
            taps += .05*err[:, None]*z.conj()/(1e-9+(abs(z)**2).sum(axis=1)[:, None])

    def predict(left, right):
        z = history(left[j], right[j], h[j])
        return (z*taps[:, None, :]).sum(axis=-1)

    def energy(z):
        return smooth(np.mean(abs(z)**2, axis=1), 1.) + 1e-18

    score = 10*np.log10(energy(u[j])/energy(u[j]-.75*predict(u, v)))
    gain = .75*curve(score, 0, 2.5)*curve(FREQ[j], 650, 260)
    delta = np.zeros_like(p)
    delta[j] = -gain[:, None]*predict(p, q)

    def render(d):
        return near+signal.istft(d, fs=RATE, nperseg=N, noverlap=N-HOP)[1][:len(near)]

    return {"adaptive": render(delta), "mvdr": render(beam_delta)}


def rumble(channels):
    """Coherence-controlled low-band attenuation on mic 0. Optional boom last."""
    x = audio(channels)
    if x.shape[0] not in (2, 3) or x.shape[1] < 384*32:
        raise ValueError("Expected two or three mics with at least 12288 samples")
    f, _, z = signal.stft(signal.resample_poly(x, 1, 32, axis=-1), fs=1500,
                          nperseg=384, noverlap=360)

    def average(data):
        return uniform_filter1d(data, 11, axis=-1, mode="nearest")

    power = average(abs(z)**2)

    def coherence(i, j):
        return abs(average(z[i]*z[j].conj()))**2/(power[i]*power[j]+1e-22)

    support = curve(coherence(0, 1), .28, .86)
    if len(x) == 3:
        support *= .45+.55*curve(np.maximum(coherence(0, 2), coherence(1, 2)), .12, .75)
    level = 10*np.log10(np.maximum(power[0], 1e-20))
    loss = curve(f[:, None], 82, 65)*(curve(f[:, None], 43, 18)*6
                                      +10*support*curve(level, -69, -47))
    delta = z[0]*(1-10**(-gaussian_filter(loss, (.65, 1.15))/20))
    cut = signal.istft(delta, fs=1500, nperseg=384, noverlap=360)[1]
    return x[0]-signal.resample_poly(cut, 32, 1)[:x.shape[1]]
