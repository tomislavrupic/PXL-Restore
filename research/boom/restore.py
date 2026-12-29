"""Offline stereo audition of the V06–V08 lav and boom experiments."""
import argparse
from pathlib import Path
import struct
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
import lav
import coherence
import partials
import calibrate

SR = 48000


def load(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Chunk \(non-data\) not understood.*", category=wavfile.WavFileWarning)
        rate, x = wavfile.read(path)
    if rate != SR or x.ndim != 2 or x.shape[1] not in (2, 3) or len(x) < SR // 4:
        raise ValueError("Expected at least 250 ms of 48 kHz audio, two or three channels")
    if x.dtype.kind == 'i':
        x = x.astype('f') / float(2**(8*x.dtype.itemsize-1))
    elif x.dtype.kind == 'f':
        x = x.astype('f')
    else:
        raise ValueError("Expected signed PCM or float WAV")
    if not np.isfinite(x).all() or abs(x).max() > 1:
        raise ValueError("Check finite levels and trim input to digital full scale")
    return x


def time_reference(path):
    """Read only the BWF sample clock. Leave identifying chunks out of the mix."""
    with open(path, 'rb') as src:
        head = src.read(12)
        if head[:4] != b'RIFF' or head[8:] != b'WAVE':
            raise ValueError("Use conventional little-endian RIFF WAV")
        while len(chunk := src.read(8)) == 8:
            tag, size = struct.unpack('<4sI', chunk)
            if tag == b'bext' and size >= 346:
                src.seek(338, 1)
                return struct.unpack('<Q', src.read(8))[0]
            src.seek(size + (size & 1), 1)
    return None


def write24(path, base, correction, scale, stamp):
    """Quantize the correction once for both channels to keep L minus R stable."""
    fmt = struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 2, SR, 6*SR, 6, 24)
    if stamp is not None:
        fmt += b'bext' + struct.pack('<I', 602) + bytes(338) + struct.pack('<Q', stamp) + bytes(256)
    size = 6 * len(base)
    if size + len(fmt) + 12 > 0xffffffff:
        raise ValueError("Split the source into smaller RIFF recordings")
    with open(path, 'xb') as out:
        out.write(b'RIFF'+struct.pack('<I',size+len(fmt)+12)+b'WAVE'+fmt+b'data'+struct.pack('<I',size))
        for i in range(0, len(base), 10*SR):
            sl = slice(i,i+10*SR)
            pcm = np.rint(base[sl].astype('d')*scale)
            pcm += np.rint(correction[sl,None].astype('d')*scale)
            if not np.isfinite(pcm).all() or abs(pcm).max() >= 2**23:
                raise ValueError("Invalid output samples")
            out.write(pcm.astype('<i4').view('u1').reshape(-1,4)[:,:3].tobytes())


def active(boom):
    # Long digital mutes should bypass both boom-dependent stages.
    size = 480
    blocks = np.pad(boom, (0, -len(boom) % size)).reshape(-1, size)
    live = np.max(abs(blocks), axis=1) > 1e-6
    level = uniform_filter1d(live.astype('f'), 35, mode='nearest')
    ramp = np.clip((level-.56)/.44, 0, 1)
    return np.repeat(ramp*ramp*(3-2*ramp)*live, size)[:len(boom)]


def render(raw, stage=8, premix=None, predict=False):
    base = lav.render(raw[:, -2:], predict) if premix is None else premix
    if base.shape != (len(raw), 2):
        raise ValueError("Premix must be stereo and match the original frame count")
    changes = {'V06': np.zeros(len(raw), dtype='f')}
    if stage == 6 or raw.shape[1] == 2:
        return base, changes
    gate = active(raw[:, 0])
    mid = base.mean(axis=1)
    change = np.zeros_like(mid)
    changes['V07'] = change
    block = 8*SR
    for i in range(0, len(raw), block):
        j = min(len(raw), i+block)
        if not gate[i:j].any():
            continue
        lo, hi = max(0,i-4*SR), min(len(raw),j+4*SR)
        change[i:j] = coherence.filters(raw[lo:hi],mid[lo:hi])[0][i-lo:j-lo]*gate[i:j]
    if stage == 7:
        return base, changes
    mid += change
    curves, counts = calibrate.profiles(raw)
    print("Frames eligible for timbre fitting per lav", *counts)
    changes.update(H08=change.copy(), V08=change.copy())
    for i in range(0, len(raw), block):
        j = min(len(raw), i+block)
        if not gate[i:j].any():
            continue
        lo, hi = max(0,i-SR), min(len(raw),j+SR)
        delta, _ = partials.process(raw[lo:hi], mid[lo:hi], curves)
        for key, d in zip(('H08','V08'), delta):
            changes[key][i:j] += d[i-lo:j-lo]*gate[i:j]
    return base, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='48 kHz WAV, boom then two lavs, or two lavs alone')
    parser.add_argument('output', type=Path)
    parser.add_argument('--stage', type=int, choices=[6,7,8], default=8)
    parser.add_argument('--predict', action='store_true', help='Fit the optional paired lav predictor')
    parser.add_argument('--premix', type=Path, help='Use a synchronized stereo premix for the V06 base')
    parser.add_argument('--layers', type=Path, help='Also save each available mix in this folder')
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a new output file")
    stamp = time_reference(a.input)
    raw = load(a.input)
    if raw.shape[1] == 2 and a.stage != 6:
        print("Two lavs detected. Using V06 only.")
    base, changes = render(raw, a.stage, load(a.premix) if a.premix else None, a.predict)
    peak = max(float(abs(base[i:i+SR]+d[i:i+SR,None]).max())
               for d in changes.values() for i in range(0, len(base), SR))
    if not np.isfinite(peak):
        raise ValueError("Invalid mix")
    scale = min(1., .98/max(peak,1e-10))*2**23
    paths = {a.output.resolve(): next(reversed(changes.values()))}
    if a.layers:
        layers = {(a.layers/(name+'.wav')).resolve(): d for name,d in changes.items()}
        if a.output.resolve() in layers and layers[a.output.resolve()] is not paths[a.output.resolve()]:
            parser.error('Output name conflicts with an earlier layer')
        paths.update(layers)
    if any(path.exists() for path in paths):
        parser.error("Choose fresh outputs")
    for path, correction in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        write24(path, base, correction, scale, stamp)
    print("Rendered", len(base), "frames at 48 kHz · gain", round(20*np.log10(scale/2**23), 3), "dB")


if __name__ == '__main__':
    main()
