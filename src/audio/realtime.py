"""Chunked replay prototype; event reconciliation is separate from window features."""
import numpy as np
from time import perf_counter
from .pipeline import features
from .advanced import event_features,spectral_features
from .adaptive import adaptive_events

class AudioBuffer:
    def __init__(self,fs):
        if not isinstance(fs,int) or fs<16000: raise ValueError("Invalid sample rate")
        self.fs=fs
        self.pending=np.empty(0)
        self.received=0
        self.emitted=0
    def push(self,chunk):
        x=np.asarray(chunk,float)
        if x.ndim!=1 or not np.isfinite(x).all(): raise ValueError("Expected finite mono samples")
        self.received+=len(x)
        joined=np.concatenate((self.pending,x))
        n=len(joined)//self.fs*self.fs
        out=[(self.emitted+i,joined[i:i+self.fs].copy()) for i in range(0,n,self.fs)]
        self.emitted+=n
        self.pending=joined[n:].copy()
        assert self.received==self.emitted+len(self.pending)
        return out

class BoundaryTracker:
    """Merge touching boundary fragments only; does not recover discarded short fragments."""
    def __init__(self):
        self.pending=None
    def update(self,offset,n,spans):
        out=[]
        spans=[(offset+a,offset+b) for a,b in spans]
        if self.pending is not None:
            a,b=self.pending
            if spans and b==offset and spans[0][0]==offset:
                spans[0]=(a,spans[0][1])
            else: out.append((a,b))
            self.pending=None
        if spans and spans[-1][1]==offset+n:
            self.pending=spans.pop()
        return out+spans
    def finish(self):
        out=[] if self.pending is None else [self.pending]
        self.pending=None
        return out

def replay(x,fs,chunk_sizes=(777,4800,1234,8192)):
    buffer=AudioBuffer(fs); tracker=BoundaryTracker()
    rows=[]; merged=[]; original=[]; pos=0; k=0
    while pos<len(x):
        size=chunk_sizes[k%len(chunk_sizes)]
        if size<=0: raise ValueError("Invalid chunk size")
        chunk=x[pos:pos+size]; pos+=len(chunk); k+=1
        for offset,y in buffer.push(chunk):
            start=perf_counter()
            spans,_,th=adaptive_events(y,fs)
            values={**features(y,fs),**event_features(y,fs,threshold=th),**spectral_features(y,fs)}
            original.extend((offset+a,offset+b) for a,b in spans)
            merged.extend(tracker.update(offset,len(y),spans))
            elapsed=perf_counter()-start
            assert len(values)==42
            rows.append(dict(start_s=offset/fs,processing_ms=elapsed*1000,adaptive_threshold=th,**values))
    merged.extend(tracker.finish())
    return rows,original,merged,dict(received=buffer.received,emitted=buffer.emitted,tail=len(buffer.pending))
