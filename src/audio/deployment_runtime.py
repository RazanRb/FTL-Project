"""Experimental streaming diagnostic, not validated insect detection."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.signal import resample_poly
from .aspids_compat import features24, FEATURES

class Detector:
    def __init__(self, path):
        self.model=json.loads(Path(path).read_text());m=self.model
        if m['schema_version']!=1 or m['features']!=FEATURES or m['aggregation_windows']!=10 or m['threshold']!=.5 or m['window_seconds']!=1: raise ValueError('Incompatible model')
        for k in ['mean','scale','coef','imputer']:
            if np.asarray(m[k]).shape!=(12,) or not np.isfinite(m[k]).all(): raise ValueError('Invalid model parameters')
        if min(m['scale'])<=0 or not np.isfinite(m['intercept']): raise ValueError('Invalid model parameters')
        self.pending=[]; self.index=0
    def push(self,x):
        v=np.array(list(features24(x).values())); good=np.isfinite(v).all() and np.max(np.abs(x))>0 and not np.any(np.abs(x)>=.999)
        self.pending.append(v if good else None);self.index+=1
        if len(self.pending)<10:return None
        items=self.pending;self.pending=[];out={'end_second':self.index,'start_second':self.index-10,'status':'invalid_audio' if any(z is None for z in items) else 'experimental_unvalidated'}
        if out['status']=='invalid_audio':return out
        m=self.model;med=np.median(items,axis=0);p=float(expit(((med-np.array(m['mean']))/np.array(m['scale']))@np.array(m['coef'])+m['intercept']));out.update(score=p,predicted=int(p>=m['threshold']));return out

class Stream48:
    def __init__(self):self.buf=np.empty(0);self.left=np.empty(0);self.closed=False
    def feed(self,x,final=False):
        if self.closed:raise ValueError('closed stream')
        x=np.asarray(x,dtype=float)
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('invalid audio')
        self.buf=np.concatenate([self.buf,x]);out=[]
        while len(self.buf)>=48000+(0 if final else 64):
            v=np.concatenate([self.left,self.buf[:48064]]);y=resample_poly(v,1,2,window=('kaiser',5.0),padtype='constant');offset=len(self.left)//2
            out.append(y[offset:offset+24000]);self.left=self.buf[47936:48000].copy();self.buf=self.buf[48000:]
        if final:self.closed=True
        return out
