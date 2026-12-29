"""Audio sources for the loopback mixer. All positions are in 48 kHz frames."""
import base64
import datetime
import json
from pathlib import Path
import re
import secrets
import struct
import zipfile

import numpy as np
import soundfile as sf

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
    origin, fps, flag = 0, None, "NDF"
    with Path(path).open("rb") as f:
        if f.read(4) != b"RIFF" or len(f.read(4)) != 4 or f.read(4) != b"WAVE":
            raise ValueError("Expected standard RIFF WAV")
        while len(head := f.read(8)) == 8:
            tag, size = struct.unpack("<4sI", head)
            end = f.tell() + size + size % 2
            if tag == b"bext" and size >= 346:
                origin = struct.unpack_from("<Q", f.read(346), 338)[0]
            if tag == b"iXML":
                payload = f.read(min(size, 1 << 20))
                rate = re.search(rb"<TIMECODE_RATE>\s*([0-9]{1,6}/[0-9]{1,5})\s*</TIMECODE_RATE>", payload)
                if rate:
                    fps = rate[1].decode("ascii")
                    if re.search(rb"<TIMECODE_FLAG>\s*DF\s*</TIMECODE_FLAG>", payload):
                        flag = "DF"
            f.seek(end)
    return origin, fps, flag


def header(n, origin=0, fps=None, flag="NDF"):
    """Build a clean BWF header and optional iXML speed metadata."""
    def chunk(name, body):
        return name + struct.pack("<I", len(body)) + body + bytes(len(body) % 2)
    if not 0 < n < (2**32 - 4096) // 6:
        raise ValueError("Output must fit one nonempty PCM24 RIFF file")
    uid = "PXL-" + secrets.token_hex(13)
    now = datetime.datetime.now(datetime.timezone.utc)
    bext = (b"PXL Restore".ljust(256, b"\0") + b"Pixel Records".ljust(32, b"\0")
            + uid.encode().ljust(32, b"\0") + now.strftime("%Y-%m-%d%H:%M:%S").encode()
            + struct.pack("<QH", origin, 1) + bytes(254))
    speed = (f"<TIMECODE_RATE>{fps}</TIMECODE_RATE><TIMECODE_FLAG>{flag}</TIMECODE_FLAG>"
             if fps else "")
    xml = (f'<BWFXML><IXML_VERSION>1.5</IXML_VERSION><FILE_UID>{uid}</FILE_UID>'
           f'<SPEED>{speed}<FILE_SAMPLE_RATE>48000</FILE_SAMPLE_RATE>'
           f'<AUDIO_BIT_DEPTH>24</AUDIO_BIT_DEPTH><TIMESTAMP_SAMPLE_RATE>48000</TIMESTAMP_SAMPLE_RATE>'
           f'<TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>{origin >> 32}</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>'
           f'<TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>{origin % 2**32}</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>'
           '</SPEED></BWFXML>')
    chunks = (b"WAVE" + chunk(b"bext", bext) + chunk(b"iXML", xml.encode()) +
              chunk(b"fmt ", struct.pack("<HHIIHH", 1, 2, RATE, RATE*6, 6, 24)) +
              b"data" + struct.pack("<I", n*6))
    return base64.b64encode(b"RIFF" + struct.pack("<I", len(chunks) + n*6) + chunks).decode()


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
    def __init__(self, path=None, layers=None):
        self.archive = None
        self.audio = None
        self.extras = []
        self.info = dict(P=BLOCK, O=OVERLAP, demos=[], packed=False, layers=False, demo=False)
        if path and path.suffix.lower() == ".zip":
            self._private(path)
            return
        if layers:
            path = layers / "V08.wav"
            self.extras = [layers / f"{stem}.wav" for stem in ("H08", "V07")]
        self.path = path
        if path:
            f = sf.info(path)
            if f.format not in ("WAV","WAVEX") or f.channels not in (1, 2) or f.samplerate != RATE:
                raise ValueError("Use a mono or stereo 48 kHz WAV. Prepare poly WAVs with research/boom first.")
            for extra in self.extras:
                g = sf.info(extra)
                if g.frames != f.frames or g.samplerate != RATE or g.channels != 2:
                    raise ValueError("Layer lengths, channels and rates must match")
            n = f.frames
            meta = clock(path)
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
