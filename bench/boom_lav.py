"""Reproduce the two-microphone fan experiment with only synthetic inputs.

Run python bench/boom_lav.py from the repository root. Speech is made locally
with FFmpeg's flite filter (slt voice) if missing from bench/fixtures.
"""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import signal
from scipy.fft import irfft, rfft
from scipy.io import wavfile

fs = 16_000
ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
OUTPUT = ROOT / "output"
PROMPTS = {
    "sample.wav": (
        48_000,
        "She picked up the keys. Then we heard the train.",
    ),
    "learn.wav": (
        fs,
        "When we were kids we used to run down to the harbour after school. "
        "My dad worked on the ferries. You could always tell which boat was "
        "coming in before you could see it. There was this particular sound. "
        "If it was getting late we would sit on the wall and wait. One September "
        "the sea came all the way up the steps. I remember sitting at the kitchen "
        "table with my shoes on. Every time I heard the gate I thought he was "
        "back. You could see the lighthouse from the stairs. It was still cold "
        "outside. Some evenings my sister would walk with me to the station. "
        "She had a blue jacket and a red bicycle with a little bell.",
    ),
}


def ensure_fixtures():
    """Generate once and return the fixture directory."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, (rate, text) in PROMPTS.items():
        path = FIXTURES / name
        if not path.exists():
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                 f"flite=text='{text}':voice=slt", "-ar", str(rate), "-n", str(path)],
                check=True,
            )
    return FIXTURES


def rms(x):
    return np.sqrt(np.mean(x * x))


def db(x):
    return 20 * np.log10(x + 1e-14)


def unit(x):
    return x / rms(x)


def read(file):
    """Read a synthetic mono fixture, resample to 16 kHz and normalize its RMS."""
    path = Path(file)
    if path.name in PROMPTS and path.parent == Path("."):
        path = FIXTURES / path.name
    rate, x = wavfile.read(path)
    if x.ndim != 1 or not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Expected non-silent mono audio in {path}")
    return unit(signal.resample_poly(x.astype(float), fs, rate))


def bp(x, lo, hi):
    sos = signal.butter(2, [lo, hi], fs=fs, btype="bandpass", output="sos")
    return signal.sosfilt(sos, x)


def filt(x, h):
    return signal.fftconvolve(x, h)[:len(x)]


def delay(x, samples):
    return np.r_[np.zeros(samples), x][:len(x)]


def _room(rng, ratio, rt, shift):
    t = np.arange(int(fs * .46)) / fs
    h = bp(rng.normal(size=len(t)), 200, 5000) * np.exp(-6.91 * t / rt)
    h[:int(fs * .038) + shift] = 0
    return h * ratio / np.linalg.norm(h)


def _early(paths):
    h = np.zeros(int(fs * .035))
    for k, v in paths:
        h[k] = v
    return h


# The paths in both experiments share these speech responses. Keep the RNG
# sequence fixed so repeated runs use exactly the same synthetic scene.
be = _early([(32, 1), (94, -.14), (194, .13), (260, .08), (430, -.05)])
le = _early([(6, .76), (7, .4), (8, .16), (32, .07), (111, -.035)])


def _responses():
    rng = np.random.default_rng(42)
    boom = _room(rng, .44, .67, 32)
    lav = _room(rng, .095, .58, 6)
    return boom, lav, rng


br, lr, _ = _responses()


def _spectra(x, n, hop):
    """Mean auto- and cross-spectra with bounded FFT workspace."""
    if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] < n:
        raise ValueError(f"Expected two finite channels of at least {n} samples")
    batch_samples = 2**19
    for start in range(0, x.shape[1], batch_samples):
        if not np.isfinite(x[:, start:start + batch_samples]).all():
            raise ValueError("Both microphone signals must be finite")
    frames = np.lib.stride_tricks.sliding_window_view(x, n, axis=-1)[:, ::hop]
    window = np.hanning(n)
    channels = n // 2 + 1
    bb, ll = np.zeros(channels), np.zeros(channels)
    bl = np.zeros(channels, dtype=complex)
    batch = max(1, batch_samples // n)
    count = frames.shape[1]
    for start in range(0, count, batch):
        boom, lav = rfft(frames[:, start:start + batch] * window, axis=-1)
        # Keep the original frame summation order independent of batch size.
        cross = boom * lav.conj()
        for b, l, c in zip(boom, lav, cross):
            bb += np.abs(b)**2
            ll += np.abs(l)**2
            bl += c
    return np.array([bb / count, ll / count, bl / count]) / np.sum(window * window)


def learn(cal, pause, rate=fs):
    """Fit fixed offline filters from a speech mixture and a speech-free interval.

    Both inputs have two synchronous channels at 16 or 48 kHz, in boom/lav
    order. Use the same input gains for calibration, room tone and evaluation.
    All FFTs and filters operate directly at the supplied sample rate.
    """
    if rate not in (fs, 48_000):
        raise ValueError("The fixed filter requires 16000 or 48000 Hz")
    scale = int(rate) // fs
    # Keep frequency spacing and physical time spans identical at both rates.
    n, noise_n = 16_384 * scale, 1024 * scale
    noise = _spectra(pause, noise_n, noise_n // 4)
    speech = _spectra(cal, n, n // 8)
    if scale != 1:
        # Keep power per Hz relative to the original regularization floors.
        noise /= scale
        speech /= scale
    nb, nl, nbl = [
        np.interp(np.arange(n // 2 + 1) / 16, np.arange(noise_n // 2 + 1), a)
        for a in noise
    ]
    b, l, bl = speech

    # Estimate the relative speech transfer function using an instrumental
    # variable with a spatial null for the observed background.
    ls = (l - nl).real.clip(0)
    cross = bl - nbl
    u = nbl.conj() / (nb + .0001)
    cross_b = cross - u.conj() * (b - nb)
    cross_l = ls - u.conj() * cross.conj()
    den = np.maximum(np.maximum(np.abs(cross_l), np.abs(cross_b) * .54),
                     .06 * nl.real + .0008)
    h = irfft(cross_b * cross_l.conj() / den**2)

    # Window the estimated impulse around the strongest path. The transition
    # into the estimated late response spans 29.375–36.875 ms after that peak.
    k = np.arange(len(h))
    k[k > n // 2] -= n
    peak = k[np.argmax(abs(h))]
    lag = (k - peak) / scale  # envelope knots are specified in 16 kHz samples
    h *= np.interp(lag, [-45, -16, 440, 850, 1550, 2600], [0, 1, 1, 1, .78, 0])
    h_late = h * np.interp(lag, [470, 590], [0., 1.])
    H = rfft(h)
    H_late = rfft(h_late)

    # Use the speech-blocked reference B − H L to estimate background at
    # the boom and lav. Predict the late tail from the corrected lav.
    power = (nb + abs(H)**2 * nl - 2 * (H.conj() * nbl).real).real
    g = (nb - H.conj() * nbl) / (power + .018 * nb + .0001)
    q = (nbl.conj() - H.conj() * nl) / (power + .018 * nb + .0001)

    def impulse(c):
        return np.roll(irfft(c), n // 2)

    return impulse(g), impulse(-H * g), impulse(-H_late * q), impulse(H_late * (1 + q * H))


def apply(X, coeff):
    """Return voice including early reflections, ambience and late reverb.

    For block rendering include len(coeff[0]) // 2 guard samples on both
    sides (clamped at file boundaries) and discard the guards after filtering.
    """
    b, l = X
    g, h, q, j = coeff

    def conv(x, kernel):
        # Centered noncausal filtering. Preserve sample count and alignment.
        offset = len(kernel) // 2
        return signal.fftconvolve(x, kernel)[offset:offset + len(x)]

    ambience = conv(b, g) + conv(l, h)
    rev = conv(b, q) + conv(l, j)
    return np.array([b - ambience - rev, ambience, rev])


def _recording(s, rng):
    """Make three known sources on two microphones for scoring."""
    n = len(s)
    t = np.arange(n) / fs
    fan = (unit(bp(rng.normal(size=n), 80, 1450)) * .78
           + unit(bp(rng.normal(size=n), 180, 5700)) * .28)
    ph = 2 * np.pi * 98 * t + 1.23 * np.sin(2 * np.pi * t * .44)
    fan += .51 * np.sin(ph) + .25 * np.sin(2 * ph + .35) + .16 * np.sin(5 * ph)
    fan *= 1 + .13 * np.sin(2 * np.pi * .41 * t + .43) + .055 * np.cos(2 * np.pi * .1 * t)
    fan *= .57

    def diffuse():
        return unit(bp(rng.normal(size=n), 140, 4700))

    amb_b = fan + .125 * delay(fan, 92) + diffuse() * .072
    amb_l = .38 * delay(fan, 19) + .054 * delay(fan, 55) + diffuse() * .048
    return np.array([
        [filt(s, be), filt(s, le)],
        [amb_b, amb_l],
        [filt(s, br), filt(s, lr)],
    ])


def _score(scene, estimate, coeff, fade, scale):
    # The filters are frozen and linear. Apply them to isolated reference
    # sources only to score leakage, never to fit the filters.
    n = len(fade)
    leakage = apply(scene[0] + scene[2], coeff)[1]
    residual = apply(scene[1], coeff)[0]
    target = scene[0, 0, :n] * fade
    return {
        "speech_in_ambience_dbfs": float(db(rms(leakage[:n] * fade * scale))),
        "background_change_in_voice_db": float(
            db(rms(residual[:n] * fade) / rms(scene[1, 0, :n] * fade))
        ),
        "voice_sdr_db": float(db(rms(target) / rms(target - estimate[0, :n] * fade))),
    }


def _comparison(pcm):
    """Four 4 s cells, matching the original mobile audition."""
    takes = pcm.astype(float) / 32768
    cuts = [
        takes[0].sum(axis=0),
        np.array([1., 10**(-15 / 20), 10**(-6 / 20)]) @ takes[0],
        takes[0, 1],
        takes[1, 1],
    ]
    reel = np.concatenate([np.pad(cut, (0, 5600)) for cut in cuts])
    if len(reel) != 16 * fs or np.max(abs(reel)) >= .9:
        raise ValueError("Unexpected audition length or peak")
    return np.rint(reel * 32768).astype("<i2")


def main():
    ensure_fixtures()
    OUTPUT.mkdir(exist_ok=True)
    _, _, rng = _responses()
    cal = _recording(read("learn.wav"), rng).sum(axis=0)
    pause = _recording(np.zeros(fs * 9), rng).sum(axis=0)
    coeff = learn(cal, pause)

    # Evaluate on a separate utterance. In the second take only the speech
    # arrival and its early reflections at the boom move by three samples.
    s = delay(np.r_[read("sample.wav"), np.zeros(int(fs * .9))], int(.24 * fs))
    original = _recording(s, rng)
    moved = original.copy()
    moved[0, 0] = delay(moved[0, 0], 3)
    scenes = [original, moved]
    estimates = np.stack([apply(scene.sum(axis=0), coeff) for scene in scenes])
    n = 58_400
    stems = estimates[:, :, :n]
    fade = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (fs * .035), 0, 1)
    scale = .86 / np.max(np.sum(abs(stems), axis=1))
    pcm = np.rint(stems * fade * scale * 32767).astype("<i2")

    boom = np.stack([scene[:, 0].sum(axis=0) for scene in scenes])
    null = np.max(abs(estimates.sum(axis=1) - boom))
    if pcm.shape != (2, 3, n) or not np.isfinite(estimates).all() or null > 1e-10:
        raise ValueError("Unexpected stem size, non-finite result or sum error")

    output_pcm = OUTPUT / "stems.pcm"
    output_wav = OUTPUT / "PXL-Boom-Lav-AB.wav"
    pcm.tofile(output_pcm)
    wavfile.write(output_wav, fs, _comparison(pcm))
    fixed, shifted = [_score(scene, est, coeff, fade, scale)
                      for scene, est in zip(scenes, estimates)]
    report = {
        "sample_rate_hz": fs,
        "duration_per_take_seconds": n / fs,
        "boom_shift_samples": 3,
        "equivalent_path_change_cm_at_343_m_s": 34300 * 3 / fs,
        "original": fixed,
        "shifted": shifted,
        "speech_leakage_change_db": (
            shifted["speech_in_ambience_dbfs"] - fixed["speech_in_ambience_dbfs"]
        ),
        "max_float_sum_error": float(null),
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [output_pcm, output_wav]},
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUTPUT / "boom.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
