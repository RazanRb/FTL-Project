"""Candidate audio features; thresholds are engineering defaults, not insect labels."""
import numpy as np
from scipy.signal import welch
from scipy.ndimage import uniform_filter1d
from scipy.fft import dct

def events(x, fs, threshold=.05, smooth_ms=1, min_ms=3, gap_ms=2):
    x=np.asarray(x,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or fs<=0 or threshold<=0 or min(smooth_ms,min_ms)<=0 or gap_ms<0:
        raise ValueError("Invalid signal or event settings")
    y=x-x.mean()
    env=np.sqrt(np.maximum(uniform_filter1d(y*y,max(1,round(fs*smooth_ms/1000)),mode='constant'),0))
    edges=np.flatnonzero(np.diff(np.r_[False,env>=threshold,False]))
    merged=[]
    for a,b in edges.reshape(-1,2):
        if merged and a-merged[-1][1]<=round(fs*gap_ms/1000):
            merged[-1]=(merged[-1][0],b)
        else: merged.append((a,b))
    return [(a,b) for a,b in merged if b-a>=max(1,round(fs*min_ms/1000))],env

def event_features(x,fs,**kwargs):
    spans,_=events(x,fs,**kwargs)
    starts=np.array([a for a,b in spans],float)/fs
    durations=np.array([b-a for a,b in spans],float)/fs
    y=np.asarray(x,float)-np.mean(x)
    return dict(pulse_count=len(spans),event_rate_hz=len(spans)*fs/len(x),
                mean_duration_s=float(durations.mean()) if len(spans) else np.nan,
                mean_onset_interval_s=float(np.diff(starts).mean()) if len(spans)>1 else np.nan,
                mean_event_peak=float(np.mean([np.max(np.abs(y[a:b])) for a,b in spans])) if spans else np.nan)

def spectral_features(x,fs):
    """Welch absolute digital power and mean/std of 13 frame MFCCs."""
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<2 or fs<16000 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio at >=16 kHz")
    f,p=welch(x-x.mean(),fs=fs,nperseg=min(4096,len(x)))
    df=f[1]-f[0]
    out={}
    for lo,hi in [(0,1000),(1000,3000),(3000,6000),(6000,8000)]:
        out[f'power_{lo}_{hi}_hz']=float(p[(f>=lo)&(f<hi)].sum()*df)
    n=round(.025*fs); hop=round(.010*fs)
    if len(x)<n: raise ValueError("Need at least 25 ms for MFCC")
    frames=np.lib.stride_tricks.sliding_window_view(x,n)[::hop].copy()
    frames-=frames.mean(axis=1,keepdims=True)
    nfft=2**int(np.ceil(np.log2(n)))
    power=abs(np.fft.rfft(frames*np.hanning(n),n=nfft))**2/nfft
    hz=np.fft.rfftfreq(nfft,1/fs)
    mel=lambda h:2595*np.log10(1+h/700)
    points=700*(10**(np.linspace(mel(0),mel(8000),28)/2595)-1)
    filters=np.array([np.maximum(0,np.minimum((hz-a)/(b-a),(c-hz)/(c-b))) for a,b,c in zip(points,points[1:],points[2:])])
    cep=dct(np.log(np.maximum(power@filters.T,1e-12)),type=2,norm='ortho',axis=1)[:,:13]
    for i in range(13):
        out[f'mfcc_{i}_mean']=float(cep[:,i].mean())
        out[f'mfcc_{i}_std']=float(cep[:,i].std())
    return out

def fixture(fs=48000):
    x=np.zeros(fs)
    for start in [.1,.3,.5,.7]:
        a=round(start*fs); n=round(.02*fs)
        x[a:a+n]=.5*np.sin(2*np.pi*4000*np.arange(n)/fs)
    return x

def noisy(x,snr_db,seed=42):
    rng=np.random.default_rng(seed)
    noise=rng.normal(size=len(x))
    return x+noise*np.sqrt(np.mean(x*x)/np.mean(noise*noise))*10**(-snr_db/20)
