"""Audio sources for the loopback mixer. All positions are in 48 kHz frames."""
import base64
import json
from pathlib import Path
import re
import struct
import zipfile

import numpy as np
import soundfile as sf

import mixpre

RATE = 48000
BLOCK = 16 * RATE
OVERLAP = RATE // 2


def fingerprint(x):
    pcm = np.clip(np.rint(x[:RATE] * 8388608.), -8388608, 8388607).astype("<i4")
    h = 2166136261
    for b in np.ascontiguousarray(pcm).view(np.uint8).reshape(-1, 4)[:, :3].tobytes():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def clock(path):
    """Retain the sample clock and optional frame rate. Discard identifying metadata."""
    meta = mixpre.read_metadata(path)
    return meta.origin, meta.fps, meta.flag


def header(n, origin=0, fps=None, flag="NDF"):
    """Base64 RIFF header for the browser's stereo PCM24 writer."""
    raw = mixpre.header(n, origin, fps, flag, labels=["Mix L", "Mix R"])
    return base64.b64encode(raw).decode()


def calibration():
    """Deterministic filtered noise bursts for checking the signal path."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(42)
    n = 12 * RATE
    t = np.arange(n) / RATE
    carrier = sosfilt(butter(3, [300, 2400], fs=RATE, btype="bandpass", output="sos"),
                     rng.normal(size=n))
    env = sum(np.exp(-((t-a)/.19)**2) for a in (1, 2, 2.45, 4, 5.2, 6, 7.3, 9.5, 10.1))
    room = sosfilt(butter(2, 5000, fs=RATE, output="sos"), rng.normal(size=(n, 2)), axis=0)
    return ((carrier * env * .24)[:, None] + .017*room).astype("float32")


def stereo(x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError("Use finite audio within full scale")
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


class Session:
    def __init__(self, path=None, layers=None, stems=None):
        if sum(v is not None for v in (path, layers, stems)) > 1:
            raise ValueError("Choose only one WAV, ZIP, layer folder or stem folder")
        self.stems = None
        self.archive = None
        self.audio = None
        self.extras = []
        self.info = dict(P=BLOCK, O=OVERLAP, demos=[], packed=False, layers=False, demo=False)
        if path and path.suffix.lower() == ".zip":
            self._private(path)
            return
        if stems:
            # Packet order for native boom/lav sessions. Reference tracks never
            # replace an estimated stem during export.
            self.stems = [Path(stems) / (name + ".wav")
                          for name in ("voice", "lav", "ambience", "late", "boom")]
            path = self.stems[-1]
            self.info["pair"] = True
        if layers:
            path = layers / "V08.wav"
            self.extras = [layers / f"{stem}.wav" for stem in ("H08", "V07")]
        self.path = path
        if path:
            f = sf.info(path)
            if f.format not in ("WAV","WAVEX") or f.channels not in (1, 2) or f.samplerate != RATE:
                raise ValueError("Use --list-tracks to inspect a polyWAV and select microphone roles.")
            for extra in self.extras:
                g = sf.info(extra)
                if g.frames != f.frames or g.samplerate != RATE or g.channels != 2:
                    raise ValueError("Layer lengths, channels and rates must match")
            n = f.frames
            meta = clock(path)
            if self.stems:
                for stem in self.stems:
                    g = sf.info(stem)
                    if ((g.frames, g.samplerate, g.channels, g.subtype) != (n, RATE, 1, "FLOAT")
                            or clock(stem) != meta):
                        raise ValueError("Use matching float32 mono stems with one 48 kHz sample clock")
        else:
            self.audio = calibration()
            n = len(self.audio)
            meta = (0, None, "NDF")
        self.info.update(N=n, header=header(n, *meta), demo=path is None, layers=bool(layers))
        env = []
        for start in range(0, n, BLOCK):
            x = self._read(start, min(BLOCK, n-start))
            if not start:
                self.info["hash"] = fingerprint(x)
            level = np.max(np.abs(x), axis=1)
            peaks = np.maximum.reduceat(level, np.arange(0, len(x), 4800))
            env.extend((np.sqrt(peaks)*255).astype(int).tolist())
        self.info["env"] = env

    def _read(self, start, n):
        if self.audio is not None:
            return self.audio[start:start+n]
        return stereo(sf.read(self.path, start=start, frames=n, dtype="float32", always_2d=True)[0])

    def _private(self, path):
        # Read only data from a trusted local V09 archive. Never run archived code.
        self.archive = z = zipfile.ZipFile(path)
        pages = [f for f in z.namelist() if f.endswith("/dist/index.html")]
        if len(pages) != 1 or z.getinfo(pages[0]).file_size > 2**20:
            raise ValueError("Expected a V09 mixer archive")
        prefix = pages[0][:-len("index.html")]
        page = z.read(pages[0]).decode()
        def setting(key):
            return json.JSONDecoder().raw_decode(page.split("const "+key+"=", 1)[1])[0]
        manifest, tests = setting("info"), setting("meta")["demos"]
        n = int(manifest["N"])
        if manifest["P"] != BLOCK or manifest["O"] != OVERLAP or len(tests) != 4:
            raise ValueError("Unsupported archive layout")
        origin = struct.unpack_from("<Q", base64.b64decode(manifest["header"]), 358)[0]
        h = int(re.search(r"getUint32\(12,true\)!==([0-9]+)", page)[1])
        self.info.update(N=n, header=header(n, origin, "25/1"), env=manifest["env"],
                         packed=True, layers=True, hash=h, demos=tests)
        self.packets = [prefix+f"p{i:02}.bin" for i in range((n+BLOCK-1)//BLOCK)]
        self.fixtures = [prefix+test["name"]+".f32" for test in tests]
        for item in self.packets+self.fixtures:
            if not 0 < z.getinfo(item).file_size < 32 << 20:
                raise ValueError("Unexpected audio packet size")

    def packet(self, i):
        n = self.info["N"]
        if not 0 <= i < (n + BLOCK-1)//BLOCK:
            raise IndexError(i)
        if self.archive:
            return self.archive.read(self.packets[i])
        start, end = max(0, i*BLOCK-OVERLAP), min((i+1)*BLOCK, n)
        if self.stems:
            lanes = np.stack([sf.read(p, start=start, frames=end-start, dtype="float32")[0]
                              for p in self.stems])
            if not np.isfinite(lanes).all() or np.max(np.abs(lanes)) > 1:
                raise ValueError("Invalid stem levels")
            if not np.allclose(lanes[0] + lanes[2] + lanes[3], lanes[4], rtol=0, atol=5e-7):
                raise ValueError("The estimated stems do not reconstruct this boom")
            return lanes.astype("<f4", copy=False).tobytes()
        x = self._read(start, end-start)
        mid = x.mean(axis=1)
        side = (x[:,0]-x[:,1]) * .5
        # Complementary low-level ambience estimate. Side stays on the ambience bus.
        from scipy.ndimage import uniform_filter1d
        energy = uniform_filter1d(mid.astype(float)**2, 2400)
        ambience = mid * np.minimum(1., .009 / np.sqrt(np.maximum(energy, 1e-12)))
        diffs = [sf.read(p, start=start, frames=len(x), dtype="float32",
                         always_2d=True)[0].mean(axis=1)-mid for p in self.extras]
        if not diffs:
            diffs = [np.zeros_like(mid)]*2
        # Input to the common decoder is L, R-L, harmonic delta, earlier delta, room.
        return np.stack((x[:,0], -2*side, *diffs, ambience)).astype("<f4").tobytes()
