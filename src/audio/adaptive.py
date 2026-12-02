"""Paired synthetic comparison; offline adaptive threshold, not insect detection."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .advanced import events

def adaptive_events(x,fs):
    _,env=events(x,fs)
    median=float(np.median(env))
    mad=float(np.median(np.abs(env-median)))
    threshold=max(.005,median+6*1.4826*mad)
    spans,env=events(x,fs,threshold=threshold)
    return spans,env,threshold

def compare():
    fs=48000
    truth=[.1,.3,.5,.7]
    rows=[]
    for kind,amps in [('equal',[.5]*4),('mixed',[.5,.25,.1,.04]),('noise_only',[0]*4)]:
        x=np.zeros(fs)
        for start,amp in zip(truth,amps):
            a=round(start*fs)
            x[a:a+960]=amp*np.sin(2*np.pi*4000*np.arange(960)/fs)
        ref=np.sqrt(np.mean(x*x)) if kind!='noise_only' else .1
        for snr in [None,30,20,10,0,-10]:
            for seed in range(1 if snr is None else 10):
                z=np.random.default_rng(seed).normal(size=fs)
                y=x if snr is None else x+z*ref/np.sqrt(np.mean(z*z))*10**(-snr/20)
                for method in ['fixed','adaptive']:
                    if method=='fixed':
                        spans,_=events(y,fs); th=.05
                    else:
                        spans,_,th=adaptive_events(y,fs)
                    remaining=truth.copy() if kind!='noise_only' else []
                    tp=0
                    for a,b in spans:
                        if remaining:
                            j=int(np.argmin(abs(np.array(remaining)-a/fs)))
                            if abs(remaining[j]-a/fs)<=.01:
                                tp+=1;remaining.pop(j)
                    rows.append(dict(kind=kind,snr='clean' if snr is None else str(snr),seed=seed,method=method,threshold=th,tp=tp,fp=len(spans)-tp,fn=len(remaining)))
    return rows
