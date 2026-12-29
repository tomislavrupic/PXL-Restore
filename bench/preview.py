"""Render one calibrated boom and lav pair at native 48 kHz, in bounded blocks."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
import soundfile as sf

if __package__:
    from . import boom_lav as dsp
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bench import boom_lav as dsp
import mixpre

RATE = 48_000
BLOCK = 8 * RATE
STEMS = ("boom", "lav", "voice", "ambience", "late", "mix", "removed")


def describe(path):
    meta = mixpre.read_metadata(path)
    print(f"{meta.rate} Hz · {meta.bits}-bit · {meta.frames} frames "
          f"({meta.frames / meta.rate:.3f} s) · BWF sample {meta.origin} · "
          f"{meta.fps + ' ' + meta.flag if meta.fps else 'no frame rate'}")
    print("Scanning levels over the full recording…", flush=True)
    peaks = np.zeros(meta.channels)
    inactive = np.zeros(meta.channels, dtype=np.int64)
    with sf.SoundFile(path) as src:
        for x in src.blocks(RATE * 4, dtype="float32", always_2d=True):
            if not np.isfinite(x).all():
                raise ValueError("Non-finite samples in the recording")
            starts = np.arange(0, len(x), RATE // 4)
            levels = np.maximum.reduceat(np.abs(x), starts, axis=0)
            peaks = np.maximum(peaks, levels.max(axis=0))
            inactive += np.diff(np.r_[starts, len(x)]) @ (levels <= 1e-6)
    print("File   Recorder    Peak dBFS   Below -120 dBFS    Label")
    for pos, (port, name) in enumerate(zip(meta.inputs, meta.names), 1):
        peak = peaks[pos - 1]
        db = f"{20*np.log10(peak):.1f}" if peak else "-inf"
        seconds = inactive[pos - 1] / RATE
        status = "   [effectively silent]" if peak <= 1e-6 else ""
        label = "".join(c for c in name if c.isprintable()) or "—"
        print(f"{pos:>4}   {str(port or '—'):>8}   {db:>10}   {seconds:>12.2f} s    {label}{status}")
    print("Select by file channel (1-based) or unique label.")


def _select(boom, lav, channels):
    first = mixpre.read_metadata(boom)
    second = mixpre.read_metadata(lav) if lav else first
    if first.rate != RATE or second.rate != RATE:
        raise ValueError("This path requires native 48 kHz files. No conversion was performed.")
    if first.frames != second.frames:
        raise ValueError("Both inputs must have the same frame count")
    if first.origin != second.origin or (first.fps and second.fps and
                                         (first.fps, first.flag) != (second.fps, second.flag)):
        raise ValueError("Inputs have different clock metadata. Align them before processing.")
    if not channels:
        if (lav and (first.channels != 1 or second.channels != 1)) or (not lav and first.channels != 2):
            raise ValueError("Inspect the take with --list-tracks, then select --channels BOOM LAV")
        channels = (1, 1 if lav else 2)
    a = mixpre.resolve(first.names, channels[0]) - 1
    b = mixpre.resolve(second.names, channels[1]) - 1
    if a == b and (not lav or Path(boom).samefile(lav)):
        raise ValueError("Select distinct channels")
    return first, a, b


def _window(interval, frames):
    start, end = interval
    if not 0 <= start < end <= frames / RATE:
        raise ValueError("Select a nonempty interval in seconds inside the recording")
    return round(start * RATE), round(end * RATE)


def _print24(folder, meta, frames, origin):
    """Mono editorial print. The float stems remain the reconstruction reference."""
    with sf.SoundFile(folder / "mix.wav") as source, (folder / "mix-24.wav").open("xb") as target:
        target.write(mixpre.header(frames, origin, meta.fps, meta.flag, 1, 24, ["Mix"]))
        for samples in source.blocks(BLOCK):
            q = np.rint(samples * 8388608).astype("<i4")
            target.write(q.view("u1").reshape(-1, 4)[:, :3].tobytes())
        if frames % 2:
            target.write(b"\0")


def _finish(files, trim):
    """Apply one trim, if required, to all seven float tracks."""
    if trim == 1:
        return
    for stream, offset in files.values():
        stream.seek(offset)
        while data := stream.read(4 * BLOCK):
            scaled = np.frombuffer(data, dtype="<f4") * trim
            stream.seek(-len(data), 1)
            stream.write(scaled.astype("<f4").tobytes())
            stream.seek(0, 1)


def render(boom, lav, channels, speech, background, output, region=None, progress=False):
    """Times are absolute seconds from file start. All output tracks share a clock."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    meta, a, b = _select(boom, lav, channels)
    cal = _window(speech, meta.frames)
    noise = _window(background, meta.frames)
    if max(cal[0], noise[0]) < min(cal[1], noise[1]):
        raise ValueError("Speech and background intervals must be disjoint")
    if cal[1] - cal[0] < 49152 or noise[1] - noise[0] < 3072:
        raise ValueError("Select at least 1.024 s of speech and 0.064 s of background")
    if cal[1] - cal[0] < 8 * RATE:
        warnings.warn("Short speech calibration can leak dialogue. Try a longer stationary excerpt.")
    lo, hi = _window(region, meta.frames) if region else (0, meta.frames)
    frames, origin = hi - lo, meta.origin + lo
    headers = {name: mixpre.header(frames, origin, meta.fps, meta.flag, 1, 32, [name])
               for name in STEMS}
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pxl-") as tmp:
        folder = Path(tmp) / "render"
        folder.mkdir()
        with ExitStack() as stack:
            source = stack.enter_context(sf.SoundFile(boom))
            other = stack.enter_context(sf.SoundFile(lav)) if lav else source
            if source.frames != meta.frames or other.frames != meta.frames:
                raise ValueError("Audio length differs from the WAV header")

            def read(start, end):
                source.seek(start)
                x = source.read(end - start, always_2d=True)
                y = x
                if other is not source:
                    other.seek(start)
                    y = other.read(end - start, always_2d=True)
                if len(x) != end - start or len(y) != end - start:
                    raise ValueError("Truncated recording")
                pair = np.stack((x[:, a], y[:, b]))
                if not np.isfinite(pair).all():
                    raise ValueError("Non-finite samples in the selected tracks")
                return pair

            speech_clip, background_clip = read(*cal), read(*noise)
            if any(np.std(x, axis=1).min() < 1e-6 for x in (speech_clip, background_clip)):
                raise ValueError("A selected microphone is effectively silent during calibration. "
                                 "Check channels and times, or run the two-lav path.")
            if np.array_equal(speech_clip[0], speech_clip[1]):
                raise ValueError("Identical tracks cannot provide a spatial reference")
            scale = dsp.rms(speech_clip[0])
            filters = dsp.learn(speech_clip / scale, background_clip / scale, rate=RATE)
            del speech_clip, background_clip
            guard = len(filters[0]) // 2
            files = {}
            for name, head in headers.items():
                stream = stack.enter_context((folder / f"{name}.wav").open("x+b"))
                stream.write(head)
                files[name] = (stream, len(head))

            peak = 0.0
            inactive = 0
            for i in range(lo, hi, BLOCK):
                j = min(hi, i + BLOCK)
                start, end = max(0, i - guard), min(meta.frames, j + guard)
                x = read(start, end)
                keep = slice(i - start, j - start)
                v, ambience, tail = dsp.apply(x / scale, filters)[:, keep] * scale
                ref, close = x[:, keep]
                # Count long digital mutes. A frozen pair cannot follow mic handovers.
                chunks = np.arange(0, len(ref), RATE // 4)
                muted = np.maximum.reduceat(np.abs(ref), chunks) <= 1e-6
                inactive += int(np.diff(np.r_[chunks, len(ref)])[muted].sum())
                mix = v + 10 ** (-15 / 20) * ambience + 10 ** (-6 / 20) * tail
                tracks = (ref, close, v, ambience, tail, mix, ref - mix)
                for name, data in zip(STEMS, tracks):
                    if not np.isfinite(data).all() or len(data) != j - i:
                        raise ValueError("Invalid output block")
                    peak = max(peak, float(np.max(np.abs(data))))
                    files[name][0].write(data.astype("<f4").tobytes())
                if progress:
                    print(f"Rendered {j-lo:,} / {frames:,} frames", flush=True)
            if inactive:
                warnings.warn(f"Boom below −120 dBFS for {inactive / RATE:.2f} s of the render. "
                              "Review those sections or use the two-lav path.")
            trim = min(1.0, .95 / max(peak, 1e-12))
            _finish(files, trim)
        _print24(folder, meta, frames, origin)
        if output.exists():
            raise FileExistsError("Choose a new output directory")
        folder.rename(output)
    return trim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boom", type=Path, help="48 kHz polyWAV or boom WAV")
    parser.add_argument("lav", type=Path, nargs="?", help="Second WAV if separate")
    parser.add_argument("--list-tracks", action="store_true", help="Inspect metadata and exit")
    parser.add_argument("--channels", nargs=2, metavar=("BOOM", "LAV"),
                        help="1-based file positions or unique iXML track names")
    for key in ["speech", "background", "region"]:
        parser.add_argument("--" + key, type=float, nargs=2, metavar=("START_SEC", "END_SEC"))
    parser.add_argument("--out", type=Path, help="New folder for all stems and the 24-bit print")
    args = parser.parse_args()
    try:
        if args.list_tracks:
            describe(args.boom)
            if args.lav:
                describe(args.lav)
            return
        if not (args.speech and args.background and args.out):
            parser.error("Rendering needs --speech, --background and --out")
        trim = render(args.boom, args.lav, args.channels, args.speech, args.background,
                      args.out, args.region, progress=True)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(f"48 kHz BWF stems and mix-24.wav in {args.out} · shared trim {dsp.db(trim):.2f} dB")


if __name__ == "__main__":
    main()
