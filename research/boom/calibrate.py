"""Estimate boom-to-lav coloration using aligned, phase-coherent foreground frames."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d
from partials import sr, f, db

N = 4800
MARGIN = 620
BANDS = 100 * 2 ** (np.arange(-2, 23) / 3)
FREQ = np.fft.rfftfreq(N, 1 / sr)
WIN = np.hanning(N).astype('f')


def delays(boom, lav):
    """Estimate integer sample delay and peak strength per frame with weighted GCC."""
    spec = boom * lav.conj()
    spec[:, :50] = 0
    spec[:, 770:] = 0
    gcc = irfft(spec / (abs(spec) + 1e-17) ** .89, axis=1)
    gcc = np.hstack((gcc[:, -MARGIN:], gcc[:, :MARGIN+1]))
    return (np.argmax(abs(gcc), axis=1) - MARGIN,
            np.max(abs(gcc), axis=1) / (np.std(gcc, axis=1) + 1e-12))


def profiles(x, max_frames=1024):
    """Estimate one curve per lav across a bounded, uniform sample of the recording."""
    t = np.arange(MARGIN, len(x)-N-MARGIN, N // 2, dtype=int)
    curves = np.zeros((2, len(f)), dtype='f')
    counts = [0, 0]
    if len(t) < 4:
        return curves, counts
    if len(t) > max_frames:
        t = t[np.linspace(0, len(t)-1, max_frames, dtype=int)]
    idx = t[:, None] + np.arange(N)
    z = [rfft(a[idx]*WIN, axis=1) / N for a in x.T]
    levels = np.array([db((abs(s[:, 16:650])**2).sum(1)) for s in z])
    for k in (1, 2):
        lag, strength = delays(z[0], z[k])
        strong = ((levels[k] > -43) & (levels[k] > levels[3-k]+6)
                  & (levels[0] > -57) & (strength > 4.7))
        counts[k-1] = int(strong.sum())
        if counts[k-1] < 4:
            continue
        y = rfft(x[:, 0][idx[strong]+lag[strong, None]] * WIN, axis=1) / N
        ref = z[k][strong]
        sign = np.sign((y[:, 50:770]*ref[:, 50:770].conj()).real.sum(1))
        y *= sign[:, None]
        ratios, coherence = [], []
        for center in BANDS:
            band = abs(FREQ-center) < max(42, .15*center)
            a, b = ref[:, band], y[:, band]
            pa = np.sum(abs(a)**2, axis=1)
            pb = np.sum(abs(b)**2, axis=1)
            cross = (a.conj()*b).sum(1)
            coh = abs(cross)**2 / (pa*pb+1e-24)
            weight = (pa / (pa.mean()+1e-20))**.7
            scale = (weight * abs(cross)).sum() / ((weight*pa).sum()+1e-20)
            ratios.append(20*np.log10(scale+1e-8))
            coherence.append((coh*pa).sum() / (pa.sum()+1e-20))
        relative = np.array(ratios) - np.median(np.array(ratios)[(BANDS>=165)&(BANDS<3800)])
        curve = gaussian_filter1d(np.clip(relative, -7, 7), .83)
        curve *= np.clip((np.array(coherence)-.10)/.40, 0, 1)
        shape = np.interp(f, [0,90,160,3500,6800,9400], [0,0,.88,.88,.65,0])
        curves[k-1] = np.clip(np.interp(f, BANDS, curve)*shape, -4, 4)
    return curves, counts
