"""Optional YAMNet screening for the local DeFormer-M renderer."""
from pathlib import Path
import numpy as np

MODEL_HASH = "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
RATE = 48000
BLOCK = 15600
STEP = 3840
FRAME = BLOCK * 3
HOP = STEP * 3
PAD = int(.36 * RATE)


def detect(values, frames):
    """Combine adjacent hits and allow a 360 ms fade outside each region."""
    p = np.asarray(values, dtype=float)
    marked = p > .75
    pairs = (p[1:] > .4) & (p[:-1] > .4)
    marked[:-1] |= pairs
    marked[1:] |= pairs
    regions = []
    for i in np.flatnonzero(marked).tolist():
        a, b = HOP*i, min(frames, HOP*i+FRAME)
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a,b])
    return regions


def envelope(regions, start, size):
    """None skips separation. Overlapping ramps take the higher weight."""
    mask = None
    for a,b in regions:
        if b+PAD <= start:
            continue
        if a-PAD >= start+size:
            break
        t = np.arange(start, start+size)
        u = np.clip(np.maximum(a-t, t-b)/PAD, 0, 1)
        shape = .5+.5*np.cos(np.pi*u)
        mask = shape if mask is None else np.maximum(mask,shape)
    return mask


def screen(source, path):
    from ai_edge_litert.interpreter import Interpreter
    from scipy.signal import resample_poly
    import soundfile as sf
    from v09 import sha
    if sha(Path(path)) != MODEL_HASH:
        raise ValueError("Expected the Google MediaPipe YAMNet float32 v1 model")
    net = Interpreter(model_path=str(path), num_threads=1)
    net.allocate_tensors()
    inp = net.get_input_details()[0]["index"]
    out = net.get_output_details()[0]["index"]
    values = []
    with sf.SoundFile(source) as f:
        n = len(f)
        if f.samplerate != RATE or f.channels != 2 or not n:
            raise ValueError("Supply the original 48 kHz stereo WAV")
        # Give the resampler a margin on both sides. Read only a minute at a time.
        for pos in range(0,n,HOP*250):
            before = min(60,pos)
            f.seek(pos-before)
            count = min(n - pos + before, before + HOP*250 + FRAME + 60)
            mono = f.read(count, dtype="float32").mean(1)
            if not np.isfinite(mono).all():
                raise ValueError("Source contains nonfinite audio")
            y = resample_poly(mono,1,3)[before//3:]
            for off in range(0, min(n-pos,HOP*250),HOP):
                t = y[off//3:off//3+BLOCK]
                net.set_tensor(inp, np.pad(t,(0,BLOCK-len(t))))
                net.invoke()
                values.append(float(net.get_tensor(out)[0,132]))
            print(f"Screened {min(n,pos+HOP*250)/RATE:.2f} s", flush=True)
    return dict(model_sha256=MODEL_HASH, rate=RATE, frames=n, hop_frames=HOP,
                window_frames=FRAME, fade_frames=PAD, score_count=len(values),
                peak=max(values), peak_start_s=values.index(max(values))*HOP/RATE,
                regions_frames=detect(values,n), music_scores=values)
