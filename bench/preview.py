"""Try the fixed boom/lav filter on a short, synchronized WAV excerpt locally."""

import argparse
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

if __package__:
    from . import boom_lav as dsp
else:
    import boom_lav as dsp


def read_channel(path, channel):
    rate, x = wavfile.read(path)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not 1 <= channel <= x.shape[1]:
        raise ValueError(f"{path.name} has no channel {channel}")
    if rate < dsp.fs:
        raise ValueError("Use source audio at 16 kHz or above")
    x = x[:, channel - 1]
    y = x.astype(float)
    if x.dtype.kind == "i":
        y /= -float(np.iinfo(x.dtype).min)
    elif x.dtype.kind == "u":
        y = (y - 128) / 128
    if not np.isfinite(y).all() or not y.any():
        raise ValueError(f"Invalid or silent input on channel {channel} of {path.name}")
    return rate, y


def render(boom, lav, channels, speech, background, output):
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    if lav is None and channels[0] == channels[1]:
        raise ValueError("Select distinct microphone channels")
    rb, b = read_channel(boom, channels[0])
    rl, l = read_channel(lav or boom, channels[1])
    if rb != rl or len(b) != len(l):
        raise ValueError("Supply synchronized excerpts with identical sample rate and length")
    if np.array_equal(b, l):
        raise ValueError("Identical tracks cannot provide a spatial reference")
    for start, end in [speech, background]:
        if not 0 <= start < end <= len(b) / rb:
            raise ValueError("Interval lies outside the recording or is empty")
    if max(speech[0], background[0]) < min(speech[1], background[1]):
        raise ValueError("Speech and background intervals must be disjoint")
    x = np.stack([b, l])
    if rb != dsp.fs:
        x = resample_poly(x, dsp.fs, rb, axis=1)

    def cut(interval):
        start, end = [round(t * dsp.fs) for t in interval]
        part = x[:, start:end]
        if len(part[0]) == 0 or np.min(np.std(part, axis=1)) < 1e-8:
            raise ValueError("Both microphones must have audio in each interval")
        return part

    cal, noise = cut(speech), cut(background)
    if cal.shape[1] < 16384 or noise.shape[1] < 1024:
        raise ValueError("Select at least 1.024 s of speech and 0.064 s of background")
    if cal.shape[1] < 8 * dsp.fs:
        warnings.warn("Short speech calibration can leak dialogue. Try a longer stationary excerpt.")
    # A shared scale keeps the mic balance intact and the fixed numerical
    # regularization comparable with the synthetic calibration.
    scale = dsp.rms(cal[0])
    filters = dsp.learn(cal / scale, noise / scale)
    voice, ambience, tail = dsp.apply(x / scale, filters) * scale
    mix = voice + 10 ** (-15 / 20) * ambience + 10 ** (-6 / 20) * tail
    tracks = {"boom": x[0], "lav": x[1], "voice": voice, "ambience": ambience,
              "late": tail, "mix": mix, "removed": x[0] - mix}
    peak = max(float(np.max(np.abs(t))) for t in tracks.values())
    if not all(np.isfinite(t).all() for t in tracks.values()) or peak == 0:
        raise ValueError("The estimated signals are invalid")
    trim = min(1.0, 0.95 / peak)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in tracks.items():
        wavfile.write(output / f"{name}.wav", dsp.fs, (data * trim).astype("<f4"))
    return trim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boom", type=Path, help="Boom WAV or multichannel WAV")
    parser.add_argument("lav", type=Path, nargs="?", help="Second WAV if separate")
    parser.add_argument("--channels", type=int, nargs=2, metavar=("BOOM", "LAV"),
                        help="1-based channel indices. Default 1 2 in a poly WAV or 1 1 in separate files")
    for key in ["speech", "background"]:
        parser.add_argument("--" + key, type=float, nargs=2, required=True,
                            metavar=("START_SEC", "END_SEC"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pair = args.channels or (1, 1 if args.lav else 2)
    try:
        trim = render(args.boom, args.lav, pair, args.speech, args.background, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"16 kHz float32 audition files in {args.out} · shared trim {dsp.db(trim):.2f} dB")


if __name__ == "__main__":
    main()
