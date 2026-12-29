"""Build a self-contained, private 12-second listening player."""
import argparse
import base64
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import sosfilt

RATE = 48000
N = RATE * 12
STEMS = ("Dialogue", "Ambience", "Early", "Late")


def read_clip(path, start):
    if not path.is_file():
        raise ValueError(f"expected a WAV file at {path}")
    with wave.open(str(path), "rb") as wav:
        width = wav.getsampwidth()
        if (wav.getframerate(), wav.getnchannels()) != (RATE, 2) or width not in (2, 3):
            raise ValueError(f"{path} requires stereo 48 kHz PCM16 or PCM24")
        if start + N > wav.getnframes():
            raise ValueError(f"{path} needs 12 full seconds after the start frame")
        wav.setpos(start)
        raw = wav.readframes(N)
    if len(raw) != N * 2 * width:
        raise ValueError(f"truncated WAV at {path}")
    if width == 2:
        return np.frombuffer(raw, "<i2").reshape(N, 2) / 32768
    b = np.frombuffer(raw, "u1").reshape(N, 2, 3).astype("i4")
    return ((b[..., 0] << 8) | (b[..., 1] << 16) | (b[..., 2] << 24)) / 2**31


def loudness(x):
    # 48 kHz K weighting, 400 ms windows at 100 ms hops, two-stage gate.
    y = sosfilt([
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585],
        [1, -2, 1, 1, -1.99004745483398, .99007225036621],
    ], x, axis=0)
    blocks = np.sum(y*y, axis=1).reshape(-1, 4800).mean(axis=1)
    power = np.convolve(blocks, [.25]*4, "valid")
    audible = power[power > 10**((-70 + .691)/10)]
    if not audible.size:
        raise ValueError("a blind comparison needs audible input on all three tracks")
    return -.691 + 10*np.log10(audible[audible > audible.mean() / 10].mean())


def encoded(x):
    pcm = np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def scene(mode, paths, start, index):
    count = 3 if mode == "listen" else 4
    if len(paths) != count:
        raise ValueError(f"{mode} requires {count} WAV files per scene")
    clips = [read_clip(Path(p), start) for p in paths]
    tracks = []
    if mode == "listen":
        levels = [loudness(x) for x in clips]
        target = min(-20, *(v - 2 - 20*np.log10(abs(x).max()) for v, x in zip(levels, clips)))
        for i, (x, v) in enumerate(zip(clips, levels), 1):
            tracks.append(dict(name=f"Input {i}", desc=f"Position {i} in the supplied order",
                               pcm=encoded(x * 10**((target-v)/20))))
    else:
        # Bound both channels even with maximum faders, distance trims and 150% width.
        bound = sum(np.maximum(abs(x), abs(1.25*x-.25*x[:, ::-1])) * 10**(db/20)
                    for x, db in zip(clips, [7.5, 6, 9, 11]))
        gain = .96 / max(1, bound.max())
        for name, x in zip(STEMS, clips):
            peak = max(1e-10, abs(x).max() * 1.001)
            tracks.append(dict(name=name, scale=float(peak * gain), pcm=encoded(x / peak)))
    return dict(title=f"Scene {index}", cue="Check the consonants and the space between words.", tracks=tracks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["listen", "faders"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", nargs="+", action="append", required=True, metavar="WAV")
    parser.add_argument("--start-frame", type=int, default=0, help="common zero-based frame offset")
    args = parser.parse_args()
    if args.start_frame < 0 or len(args.scene) > 3 or args.output.suffix.lower() != ".html":
        parser.error("use a nonnegative start frame, one to three scenes and a new .html file")
    try:
        page = Path(__file__).with_name(args.mode + ".template.html").read_text(encoding="utf-8")
        if page.count("__DATA__") != 1:
            raise ValueError("template must have one data placeholder")
        data = [scene(args.mode, paths, args.start_frame, i) for i, paths in enumerate(args.scene, 1)]
        content = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
        with args.output.open("x", encoding="utf-8") as out:
            out.write(page.replace("__DATA__", content))
    except (OSError, EOFError, ValueError, wave.Error) as error:
        parser.error(str(error) or "invalid or incomplete WAV input")


if __name__ == "__main__":
    main()
