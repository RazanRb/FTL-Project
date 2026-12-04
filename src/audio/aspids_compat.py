"""ASPIDS 12-feature compatibility; original EDA definitions, not activity detection."""
import numpy as np
from scipy.signal import welch, resample_poly

BANDS=[(0,500),(500,1000),(1000,3000),(3000,6000),(6000,12000)]
FEATURES=['RMS','Peak_Amplitude','Crest_Factor','Zero_Crossing_Rate','Spectral_Centroid_Hz','Spectral_Bandwidth_Hz','Spectral_Entropy']+[f'Band_{a}_{z}_Ratio' for a,z in BANDS]

def features24(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(24000,) or not np.isfinite(x).all():
        raise ValueError('Expected finite mono 1-second 24 kHz window')
    sr=24000
    rms=np.sqrt(np.mean(x*x)); peak=np.max(np.abs(x))
    f,p=welch(x,fs=sr,window='hann',nperseg=1024,noverlap=512,scaling='density')
    total=p.sum(); prob=p/total if total>0 else np.full(len(p),np.nan); c=np.sum(f*prob)
    vals=[rms,peak,peak/max(rms,1e-20),np.mean(np.signbit(x[1:])!=np.signbit(x[:-1])),c,np.sqrt(np.sum((f-c)**2*prob)),-np.sum(prob*np.log2(prob+1e-20))/np.log2(len(prob))]
    vals += [prob[(f>=a)&((f<=z) if z==sr/2 else (f<z))].sum() for a,z in BANDS]
    return dict(zip(FEATURES,vals))

def select_mono(x,channel=None):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim==2:
        if channel is None or not 0<=channel<x.shape[1]: raise ValueError('Explicit valid channel required')
        x=x[:,channel]
    elif x.ndim!=1: raise ValueError('Expected mono or frames x channels')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite audio')
    return x

def resample_recording(x,fs):
    x=select_mono(x)
    if fs==24000: return x
    if fs==48000: return resample_poly(x,1,2,window=('kaiser',5.0),padtype='constant')
    raise ValueError('Only 24 or 48 kHz supported')

def windows24(x,fs):
    """Complete one-second windows; offline 48k conversion with 64 input samples context.
    Future streaming must retain left context and wait for right context, except EOF.
    No padded partial windows; recording boundaries zero padded by resample_poly.
    """
    x=select_mono(x)
    if fs not in (24000,48000): raise ValueError('Unsupported rate')
    for start in range(0,len(x)-fs+1,fs):
        if fs==24000:
            yield start//fs,x[start:start+fs]
        else:
            left=max(0,start-64); right=min(len(x),start+fs+64)
            y=resample_recording(x[left:right],fs)
            offset=(start-left)//2
            yield start//fs,y[offset:offset+24000]
