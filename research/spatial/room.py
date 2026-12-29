"""Room estimation and decorrelated stereo return from a single boom."""
import numpy as np
from scipy import signal as sig
from scipy.ndimage import gaussian_filter as blur, gaussian_filter1d as smooth
from scipy.ndimage import maximum_filter1d as maxsmooth

sr = 48000


def shape(x, low, high):
    a = np.clip((x-low)/(high-low), 0, 1)
    return a*a*(3-2*a)


N=2304
H=384
f=np.fft.rfftfreq(N,1/sr)[:,None].astype('f')
def tf(x):
    return sig.stft(x,fs=sr,nperseg=N,noverlap=N-H)[2]
def inv(z,n):
    return sig.istft(z,fs=sr,nperseg=N,noverlap=N-H)[1][:n].astype('f')
def power(z):return abs(z)**2+1e-19
def profile(e,mask):return smooth(e[:,mask].mean(axis=-1),1.25)[:,None]+1e-18
def room(channels, pauses, voice=None):
    """48 kHz mono room estimate. Supply boom, lead lav, other lav, in that order."""
    x = np.asarray(channels, dtype=float)
    if x.ndim != 2 or x.shape[0] != 3 or x.shape[1] < N or not np.isfinite(x).all():
        raise ValueError("Expected three finite channels of at least 2304 samples")
    if voice is None:
        voice = np.zeros_like(x[0])
    voice = np.asarray(voice, dtype=float)
    if voice.shape != x[0].shape or not np.isfinite(voice).all():
        raise ValueError("Speech guide must match input length")
    z = tf(x[0])
    centers = np.arange(z.shape[1])*H
    keep = np.zeros(len(centers), bool)
    for start, end in pauses:
        if not 0 <= start < end <= x.shape[1]:
            raise ValueError("Pause bounds must lie inside the audio")
        keep |= (centers-N//2 >= start) & (centers+N//2 <= end)
    if not keep.any():
        raise ValueError("Need at least one full frame in a marked pause")
    pauses = keep
    E=power(z)
    bed=profile(E,pauses)
    # Use both lavs independently, including any off-axis reply. Never add
    # lavs directly as a positive room send. Small lag spread covers motion.
    seen=np.zeros(z.shape,'f')
    for ch in [1,2]:
        A=power(tf(x[ch]))
        ambient=profile(A,pauses)
        occ=shape(10*np.log10(blur(A,(1.,1))/ambient),2,17 if ch==1 else 13)
        seen=np.maximum(seen,occ)
    V=power(tf(voice))
    # Missing a speaker with the guide must not disable the other lav detectors.
    guide=shape(10*np.log10(blur(V,(1.,.85))/profile(power(tf(x[1])),pauses)),-9,9)
    support=blur(maxsmooth(np.maximum(guide,.89*seen),size=3,axis=1),(1.2,.7))
    # Local complex projection, using a moving 56 ms standard deviation.
    # Mic delays are embedded as phase in the per-frequency transfer.
    # Require consistent coherence and lav evidence to avoid learning all the room.
    clean=z.copy()
    for ch in [1,2]:
        R=tf(x[ch])
        e=power(R)
        refpower=smooth(e,7,axis=1)
        zpower=smooth(power(clean),7,axis=1)
        cross=smooth(clean*np.conj(R),7,axis=1)
        coherence=abs(cross)**2/(refpower*zpower+1e-30)
        exc=shape(10*np.log10(blur(e,(.7,1.3))/profile(e,pauses)),2.,11.)
        gain=.96*shape(coherence,.13,.61)*exc
        clean-=gain*R*cross/(refpower+profile(e,pauses)*.30+1e-18)
    z=clean
    E=power(z)
    # A local, robust level estimate follows slow changes in the noise bed.
    # Limit the contribution from any time-frequency cell dominated by dialogue.
    p=blur(E,(.9,.95))
    reliable=(1-support)**2
    acc=blur(reliable*np.minimum(p,bed*3),(1.5,26))
    weight=blur(reliable,(1.5,26))
    noise=(acc+.20*bed)/(weight+.20)
    noise=np.maximum(.35*bed,np.minimum(noise,2.1*bed))
    direct=shape(10*np.log10(p/noise),1.0,12.)
    # Soft ceiling per cell. Retain the complex boom spectrum and release on
    # decays. No hole filling with generated material or transplanted ambience.
    ratio=np.sqrt(E/noise)
    p_voice=np.maximum(support,.86*direct)
    ceiling=2.15-.96*p_voice
    cap=(1+(ratio/ceiling)**4)**(-.25)
    weight=(.17+.83*p_voice)*shape(f,76,182)
    gain=(1-weight)+weight*cap
    bound=np.minimum(1,np.sqrt(noise/p)*(1.09+1.15*(1-support)))
    gain=np.minimum(gain, bound)
    gain=blur(gain,(.43,.57))
    # A hard safety ceiling protects from high peaks surviving mask smoothing.
    gain=np.minimum(gain,(2.75-1.54*p_voice)/np.maximum(.001,ratio))
    return inv(z*gain,x.shape[-1])
def hp(y,hz,n=3):
    return sig.sosfilt(sig.butter(n,hz,fs=sr,btype='high',output='sos'),y)
def spread(x):
    # Cascaded Schroeder all-passes. Fixed coefficients and unit magnitude.
    # Implement as independent recursions on interleaved delay phases.
    def stage(u,d,k):
        v=np.pad(u,(0,(-len(u))%d)).reshape(-1,d)
        return sig.lfilter([k,1.],[1.,k],v,axis=0).ravel()[:len(u)]
    y=hp(x,210,4)
    for samples,g in [(29,.57),(43,-.54),(71,.52),(101,-.47),(151,.56),(211,-.58),(293,.46)]:
        y=stage(y,samples,g)
    return y


def stereo(dialogue, ambience, width=1., trim=1.):
    """Return left and right with the dialogue identically centered."""
    dialogue = np.asarray(dialogue, dtype=float)
    ambience = np.asarray(ambience, dtype=float)
    if dialogue.ndim != 1 or dialogue.shape != ambience.shape:
        raise ValueError("Supply equal-length mono channels")
    bed = hp(ambience, 128)*trim
    mid = dialogue+bed
    side = .79*width*spread(bed)
    return np.stack((mid+side, mid-side))
