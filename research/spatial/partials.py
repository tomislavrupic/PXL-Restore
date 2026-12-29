"""Held-out harmonic estimation using phase-coherent donor tracks."""
import numpy as np


def predict(flanks,d):
    """Both endpoints mapped with one regularized complex transfer per donor.
    Stability from how well one transfer explains both endpoints. No true
    middle coefficient or target pitch is given to the predictor.
    """
    flanks = np.asarray(flanks, dtype=complex)
    d = np.asarray(d, dtype=complex)
    if flanks.shape != (2,) or d.ndim != 2 or d.shape[1] != 3 or not len(d):
        raise ValueError("Expected two flanks and a three-cell row per donor")
    baseline=flanks.mean()
    ends=d[:,[0,2]]
    power=(abs(ends)**2).sum(axis=1)
    strength=np.sum(abs(flanks)**2)
    tr=(ends.conj()@flanks)/(power+.008*strength+1e-14)
    estimates=d[:,1]*tr
    limit=1.7*np.sqrt(strength/2)
    estimates*=np.minimum(1,limit/(abs(estimates)+1e-12))
    relerr=np.sum(abs(ends*tr[:,None]-flanks)**2,axis=1)/(strength+1e-15)
    quality=np.maximum(0,1-relerr)**2
    blend=np.clip(1.3*quality-.32,0,.97)
    single=baseline+(estimates-baseline)*blend
    weights=quality**2
    multi=(single@weights)/(weights.sum()+1e-14) if weights.sum()>1e-10 else baseline
    return baseline,single,multi,quality


def estimate(target_flanks, donors, pitch, harmonics=6, rate=48000):
    """Predict complex middle-cell harmonics from a donor-derived pitch curve.

    Target flanks have shape (2, samples). Aligned donors have shape
    (microphones, 3, samples). Pitch is sampled once per sample across
    those three cells. The missing target cell is never an input.
    """
    left_right = np.asarray(target_flanks, dtype=float)
    x = np.asarray(donors, dtype=float)
    f = np.asarray(pitch, dtype=float)
    if x.ndim != 3 or x.shape[1] != 3 or x.shape[2] < 4:
        raise ValueError("Expected three equal cells for each donor")
    n = x.shape[2]
    if left_right.shape != (2, n) or f.shape != (3*n,):
        raise ValueError("Mismatched cell lengths")
    if not all(np.isfinite(a).all() for a in (left_right, x, f)):
        raise ValueError("Non-finite samples")
    if harmonics < 1 or f.min() <= 0 or f.max()*harmonics >= rate/2:
        raise ValueError("Provide voiced pitch with harmonics below Nyquist")
    phase = np.exp(-2j*np.pi*np.cumsum(f)/rate)
    w = np.hanning(n)
    out = []
    for h in range(1, harmonics+1):
        kernel = (phase**h).reshape(3, n)*(2*w/w.sum())
        flanks = (left_right*kernel[[0, 2]]).sum(axis=-1)
        coeff = (x*kernel).sum(axis=-1)
        baseline, _, multi, _ = predict(flanks, coeff)
        out.append((baseline, multi))
    return np.asarray(out).T
