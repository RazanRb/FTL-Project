"""Read raw S32_LE 48k stereo frames from stdin; diagnostic only."""
import argparse,json,sys,time
import numpy as np
from .deployment_runtime import Detector,Stream48

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--channel',type=int,required=True,choices=[0,1])
    p.add_argument('--finite-replay',action='store_true',help='Flush final complete window at EOF; not for live capture')
    a=p.parse_args();d=Detector(a.model);s=Stream48();tail=b''
    print('EXPERIMENTAL ONLY: scores are not validated infestation decisions',file=sys.stderr,flush=True)
    def process(windows):
        for y in windows:
            start=time.perf_counter();r=d.push(y);ms=(time.perf_counter()-start)*1000
            if r is not None:
                r['last_window_feature_inference_ms']=ms
                print(json.dumps(r,allow_nan=False),flush=True)
    while True:
        raw=sys.stdin.buffer.read(8192)
        if not raw:break
        raw=tail+raw;n=len(raw)//8*8;tail=raw[n:]
        if n:
            x=np.frombuffer(raw[:n],dtype='<i4').reshape(-1,2)[:,a.channel].astype(np.float64)/2147483648
            process(s.feed(x))
    if tail:raise RuntimeError('Truncated PCM frame')
    if a.finite_replay:process(s.feed([],final=True))
    else:raise RuntimeError('Capture ended; pending windows discarded. Restart capture after checking ALSA.')

if __name__=='__main__':main()
