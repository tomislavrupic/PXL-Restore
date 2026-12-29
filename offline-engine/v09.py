"""Noncommercial research renderer for PXL Restore. Model inference is local only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import numpy as np
import soundfile as sf

RATE = 48000
WINDOW = 4 * RATE
HOP = WINDOW // 2
MODEL = "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"
INSTRUMENTS = ("drums", "bass", "piano", "ac_guitar", "e_guitar", "wind",
               "pitched_perc", "keys", "sitar", "strings")
HEAD = struct.Struct("<4sIII")
# A periodic Hann, normalized by the realized weight sum at both ends.
HANN = np.maximum(0.01, np.hanning(WINDOW + 1)[:-1]).astype(np.float32)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(x):
    pcm = np.clip(np.rint(x[:RATE] * 8388608.), -8388608, 8388607).astype("<i4")
    h = 2166136261
    for b in np.ascontiguousarray(pcm).view(np.uint8).reshape(-1, 4)[:, :3].tobytes():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def starts(n):
    last = max(0, n - WINDOW)
    yield from range(0, last + 1, HOP)
    if last % HOP:
        yield last


def summaries(z):
    """The input dictionary contains [samples, channels] float32 stems."""
    voice = np.asarray(z["vocals"]).mean(axis=1)
    music = sum(np.asarray(z[k]).mean(axis=1) for k in INSTRUMENTS)
    return np.stack((voice, music), axis=1).astype("float32")


class Inference:
    """Load once, after the first cache miss. CPU only, one native 4 s input."""
    def __init__(self, path, threads):
        self.path, self.threads, self.model = path, threads, None

    def __call__(self, x):
        import torch
        if self.model is None:
            from deformer import Separator, load_model
            from low import limit, serial
            torch.set_num_threads(self.threads)
            torch.set_num_interop_threads(1)
            model = load_model(self.path, device="cpu")
            limit(model)
            model._decode = serial.__get__(model)
            self.model = Separator(model)
        with torch.inference_mode():
            z = self.model.separate(torch.from_numpy(x.T.copy()), RATE)
            return summaries({k: v.numpy().T for k, v in z.items()})


def laboratory(path):
    def cached(x):
        with np.load(path, allow_pickle=False) as z:
            if z["src"].shape != x.shape or np.max(np.abs(z["src"] - x)) > 1.3e-7:
                raise ValueError("NPZ input must match the corresponding four-second WAV")
            return summaries(z)
    return cached


def smooth_bins(x, n):
    kernel = np.hanning(2 * n + 3)[1:-1]
    return np.convolve(np.pad(x, n, mode="edge"), kernel / kernel.sum(), mode="valid")


def correction(x, prediction):
    """One bounded guide for one loaded window. Smooth 10 ms power estimates."""
    centre = x.mean(axis=1, dtype=np.float64)
    voice, music = prediction.T.astype(np.float64)
    residual = centre - voice
    block = RATE // 100
    def average(z):
        return smooth_bins(z.reshape(-1, block).mean(axis=1), 55)
    source_power = average(centre**2)
    music_power = average(music**2)
    residual_power = average(residual**2)
    # Silence and low-level artefacts must not look like a loud instrument.
    ratio = 10 * np.log10((music_power + 1e-14) / np.maximum(source_power, 1e-6))
    # The original V09 B decision is an upper bound on the moving decision.
    # This rejects a transient false trigger at a four-second model boundary.
    overall = 10 * np.log10((np.mean(music**2) + 1e-14)
                             / max(np.mean(centre**2), 1e-6))
    ramp = np.clip((np.minimum(overall, ratio) + 32) / 12, 0, 1)
    floor = np.clip((10 * np.log10(music_power + 1e-14) + 60) / 10, 0, 1)
    agreement = average(music * residual) / np.sqrt(music_power * residual_power + 1e-24)
    guard = np.clip((agreement - .35) / .4, 0, 1)
    strength = np.clip(.85 * smooth_bins(ramp * floor * guard, 15), 0., .85)
    gain = np.interp(np.arange(len(x)), (np.arange(len(strength)) + .5) * block, strength)
    return -gain * residual, gain


def cached_prediction(path, x, infer):
    def valid(a):
        return a.dtype == np.float32 and a.shape == (WINDOW, 2) and np.isfinite(a).all()
    if path.exists():
        try:
            a = np.load(path, allow_pickle=False)
            if valid(a):
                return a, True
        except (ValueError, EOFError, OSError):
            pass
    a = infer(x)
    if not valid(a):
        raise ValueError("Invalid source estimate, refusing to save")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.save(f, a, allow_pickle=False)
    os.replace(f.name, path)
    return a, False


def fit_pcm(x, delta):
    """Only clamp the shared centre delta. The side is never independently trimmed."""
    lo = np.maximum(-32768, np.ceil((-1. - x.min(axis=1).astype(float)) * 32768))
    hi = np.minimum(32767, np.floor((1. - 2**-23 - x.max(axis=1).astype(float)) * 32768))
    q = np.rint(delta * 32768)
    safe = np.clip(q, lo, hi)
    return safe.astype("<i2"), int(np.count_nonzero(q != safe))


def render(source, folder, infer, model_id, screen_model=None):
    source, folder = Path(source), Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    data_file = folder / "Music-Bleed.pxl9"
    wav_file = folder / "V09-preview.wav"
    report_file = folder / "V09-report.json"
    if any(p.exists() for p in (data_file, wav_file, report_file)):
        raise FileExistsError("Choose a fresh output directory to protect earlier renders")
    identity = sha(source)
    from screen_music import screen, envelope
    screening = screen(source, screen_model) if screen_model is not None else None
    cache = folder / "cache" / (identity + "-" + model_id)
    cache.mkdir(parents=True, exist_ok=True)
    start_clock = time.monotonic()
    with sf.SoundFile(source) as f, tempfile.TemporaryDirectory(dir=folder) as temp:
        if f.format not in ("WAV", "WAVEX", "RF64") or f.channels != 2 or f.samplerate != RATE:
            raise ValueError("Supply the original 48 kHz stereo WAV")
        n = len(f)
        if not 0 < n < (2**32 - 4096) // 6:
            raise ValueError("Input must fit a nonempty PCM24 RIFF WAV")
        fnv = fingerprint(f.read(RATE, always_2d=True))
        total = 1 + max(0, n - WINDOW + HOP - 1) // HOP
        report = {"frames": n, "sample_rate": RATE, "source_sha256": identity,
                  "fnv1a": fnv, "model": model_id, "windows": total,
                  "screening": screening, "skipped_windows": 0, "cached_windows": 0, "limited_frames": 0, "active_frames": 0,
                  "modified_frames": 0, "max_gain": 0., "peak": 0.}
        # Only the uncommitted window tail remains in RAM.
        tail = np.zeros((WINDOW, 3), dtype=np.float64)
        offset = 0
        with open(Path(temp)/data_file.name, "wb") as guide, sf.SoundFile(
            Path(temp)/wav_file.name, "w", samplerate=RATE, channels=2, subtype="PCM_24"
        ) as out:
            guide.write(HEAD.pack(b"PXL9", RATE, n, fnv))
            def flush(end):
                nonlocal offset
                count = end - offset
                if not count:
                    return
                f.seek(offset)
                x = f.read(count, dtype="float32")
                if len(x) != count or np.any(tail[:count, 2] <= 0):
                    raise ValueError("Missing source or window coverage")
                d, gain = (tail[:count, :2] / tail[:count, 2:]).T
                # Fade only at real file boundaries.
                t = np.arange(offset, end)
                d *= np.minimum(1., np.minimum(t, n - 1 - t) / 960.)
                q, limited = fit_pcm(x, d)
                y = x + (q.astype("float32") / 32768.)[:, None]
                guide.write(q.tobytes())
                out.write(y)
                report["limited_frames"] += limited
                report["active_frames"] += int(np.count_nonzero(gain >= .01))
                report["modified_frames"] += int(np.count_nonzero(q))
                report["max_gain"] = max(report["max_gain"], float(gain.max()))
                report["peak"] = max(report["peak"], float(np.abs(y).max()))
                tail[:-count] = tail[count:].copy()
                tail[-count:] = 0
                offset = end

            for i, t in enumerate(starts(n)):
                flush(t)
                f.seek(t)
                x = f.read(WINDOW, dtype="float32", fill_value=0)
                if not np.isfinite(x).all() or x.max() > 1 - 2**-23 or x.min() < -1:
                    raise ValueError("Use finite samples within the PCM24 range")
                region = None
                if screening is not None:
                    region = envelope(screening["regions_frames"], t, WINDOW)
                    if region is None:
                        report["skipped_windows"] += 1
                        tail[:, 2] += HANN
                        continue
                print(f"Window {i+1}/{total} at {t/RATE:.3f} s", flush=True)
                estimates, hit = cached_prediction(cache / f"{t}.npy", x, infer)
                report["cached_windows"] += int(hit)
                change, gain = correction(x, estimates)
                if region is not None:
                    change *= region
                    gain *= region
                tail[:, 0] += change * HANN
                tail[:, 1] += gain * HANN
                tail[:, 2] += HANN
            flush(n)
        if (Path(temp)/data_file.name).stat().st_size != HEAD.size + n * 2:
            raise ValueError("Guide length mismatch")
        if sf.info(Path(temp)/wav_file.name).frames != n or sha(source) != identity:
            raise ValueError("Source changed during processing or render length mismatch")
        report["elapsed_seconds"] = round(time.monotonic() - start_clock, 2)
        (Path(temp)/report_file.name).write_text(json.dumps(report, indent=2))
        for p in (wav_file, data_file, report_file):
            os.replace(Path(temp)/p.name, p)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--checkpoint", type=Path)
    arg.add_argument("--lab", type=Path, help="One matching four-second V09 lab NPZ")
    parser.add_argument("--screen", type=Path, help="Optional YAMNet tflite model. Process detected music regions only.")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.checkpoint:
        if sha(args.checkpoint) != MODEL:
            parser.error("Expected the released deformer_m.pt, SHA-256 mismatch")
        if args.threads < 1:
            parser.error("--threads must be positive")
        infer = Inference(args.checkpoint, args.threads)
        key = "deformer-m-" + MODEL
    else:
        if sf.info(args.source).frames != WINDOW:
            parser.error("--lab requires exactly four seconds")
        infer = laboratory(args.lab)
        key = "cached-lab-" + sha(args.lab)
    result = render(args.source, args.out, infer, key, args.screen)
    if result["screening"] is not None:
        result["screening"].pop("music_scores")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
