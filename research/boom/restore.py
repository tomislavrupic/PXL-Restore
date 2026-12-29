"""Offline stereo audition of the V06–V08 lav and boom experiments."""
import argparse
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
import lav
import coherence
import partials
import calibrate

# The command can be run from the project root or from research/boom.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mixpre

SR = 48000


def indices(names, channels=None):
    """Resolve the requested mic roles to one-based physical file positions."""
    if channels is None:
        if len(names) not in (2, 3):
            raise ValueError("Specify --channels BOOM LAV_A LAV_B or --channels LAV_A LAV_B")
        return list(range(1, len(names) + 1))
    if len(channels) not in (2, 3):
        raise ValueError("Select exactly two lavs, optionally preceded by one boom")
    chosen = [mixpre.resolve(names, item) for item in channels]
    if len(set(chosen)) != len(chosen):
        raise ValueError("Each microphone must use a distinct source channel")
    return chosen


def load(path, channels=None, *, metadata=None):
    """Decode only the selected lanes into a persistent float32 buffer."""
    meta = metadata if metadata is not None else mixpre.read_metadata(path)
    chosen = np.asarray(indices(meta.names, channels)) - 1
    with sf.SoundFile(path) as src:
        if src.samplerate != SR or src.frames < SR // 4:
            raise ValueError("Expected at least 250 ms of 48 kHz audio")
        if src.subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
            raise ValueError("Expected signed PCM or float WAV")
        if (src.frames, src.channels) != (meta.frames, meta.channels):
            raise ValueError("Audio length or channel count disagrees with WAV metadata")
        x = np.empty((src.frames, len(chosen)), dtype='f')
        pos = 0
        for data in src.blocks(blocksize=SR, dtype='float32', always_2d=True):
            block = data[:, chosen]
            if not np.isfinite(block).all() or abs(block).max() > 1:
                raise ValueError("Check finite levels and trim selected tracks to digital full scale")
            x[pos:pos+len(block)] = block
            pos += len(block)
        if pos != len(x):
            raise ValueError("Unexpected end of WAV data")
    return x


def time_reference(path):
    """Read the input BWF sample clock using the shared MixPre parser."""
    return mixpre.read_metadata(path).origin


def write24(path, base, correction, scale, stamp, fps=None, flag="NDF"):
    """Quantize the correction once for both channels to keep L minus R stable."""
    header = mixpre.header(len(base), stamp or 0, fps, flag, channels=2, bits=24,
                           labels=("Mix L", "Mix R"))
    with open(path, 'xb') as out:
        out.write(header)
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
    if not gate.any():
        print("Boom inactive. Keeping the two-lav mix in all requested layers.")
        changes["V07"] = changes["V06"]
        if stage == 8:
            changes.update(H08=changes["V06"], V08=changes["V06"])
        return base, changes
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
    parser.add_argument('--channels', nargs='+', metavar='TRACK',
                        help='One-based file positions or unique labels in boom, lav A, lav B order. '
                             'For two lavs alone supply just lav A and lav B.')
    parser.add_argument('--stage', type=int, choices=[6,7,8], default=8)
    parser.add_argument('--predict', action='store_true', help='Fit the optional paired lav predictor')
    parser.add_argument('--premix', type=Path, help='Use a synchronized stereo premix for the V06 base')
    parser.add_argument('--layers', type=Path, help='Also save each available mix in this folder')
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a new output file")
    try:
        meta = mixpre.read_metadata(a.input)
        chosen = indices(meta.names, a.channels)
        raw = load(a.input, a.channels, metadata=meta)
        premix = load(a.premix) if a.premix else None
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    roles = ("boom", "lav A", "lav B")[-len(chosen):]
    print("Source tracks:", ", ".join(f"{role} = {i}" for role, i in zip(roles, chosen)))
    if raw.shape[1] == 2 and a.stage != 6:
        print("Two lavs detected. Using V06 only.")
    base, changes = render(raw, a.stage, premix, a.predict)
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
        write24(path, base, correction, scale, meta.origin, meta.fps, meta.flag)
    print("Rendered", len(base), "frames at 48 kHz · gain", round(20*np.log10(scale/2**23), 3), "dB")


if __name__ == '__main__':
    main()
