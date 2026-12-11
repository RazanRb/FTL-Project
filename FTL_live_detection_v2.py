#!/usr/bin/env python3
"""FTL experimental acoustic detection; not a validated infestation alarm.
Standalone adaptation of src/audio/{aspids_compat,deployment_runtime,pi_monitored}."""
import argparse, hashlib, json, os, re, selectors, subprocess, time, wave
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.signal import welch, resample_poly
from scipy.special import expit

MODEL_BYTES = b'{\n  "schema_version": 1,\n  "model": "LR_drop_band_noise_gain_aug_v2_experimental",\n  "experimental": true,\n  "features": [\n    "RMS",\n    "Peak_Amplitude",\n    "Crest_Factor",\n    "Zero_Crossing_Rate",\n    "Spectral_Centroid_Hz",\n    "Spectral_Bandwidth_Hz",\n    "Spectral_Entropy",\n    "Band_0_500_Ratio",\n    "Band_500_1000_Ratio",\n    "Band_1000_3000_Ratio",\n    "Band_3000_6000_Ratio",\n    "Band_6000_12000_Ratio"\n  ],\n  "window_seconds": 1,\n  "aggregation_windows": 10,\n  "threshold": 0.5,\n  "imputer": [\n    0.00155932637977395,\n    0.0048647418202554995,\n    3.0006355219592,\n    0.0205112713029709,\n    88.6035093996382,\n    579.5929022997732,\n    0.2157184068791948,\n    0.9871201221274636,\n    0.0019722626061988,\n    0.0036245698443543,\n    0.0027553782980899,\n    0.0035602782093821003\n  ],\n  "mean": [\n    0.002570213518272306,\n    0.008078101052464079,\n    3.0704671580973946,\n    0.044919502818790244,\n    344.182136225828,\n    1035.6224693822733,\n    0.2537023348876343,\n    0.946285057634404,\n    0.0,\n    0.010768045888597118,\n    0.013408128676932033,\n    0.025660980704115557\n  ],\n  "scale": [\n    0.0036922994228820428,\n    0.012705235803514636,\n    0.36408931752656576,\n    0.04718559327544242,\n    521.371361254014,\n    997.2805490823147,\n    0.10698202790550487,\n    0.08434050218153857,\n    1.0,\n    0.01596044877734653,\n    0.021843774031102423,\n    0.043668701752482136\n  ],\n  "coef": [\n    -1.657301542280183,\n    1.0195751462663132,\n    -0.6732094657831521,\n    -5.2106684116853375,\n    -1.2180987400516294,\n    6.277709634609889,\n    -0.6828750673972599,\n    -2.5552768314126557,\n    0.0,\n    1.7194087321556593,\n    2.2977704336198768,\n    -3.202341572195025\n  ],\n  "intercept": 1.9225686296273743,\n  "training_files": 432,\n  "training_groups": 30,\n  "training_vectors": 2160,\n  "training_scenarios": [\n    "clean",\n    "gain_minus6",\n    "gain_plus6",\n    "noise20",\n    "noise10"\n  ],\n  "source_sha256": [\n    "511bc4b70a52035576acee1da8a6d6e388562059c5e09e20a2c6bea6b4e0279d",\n    "caee93791f52c414fec35b09c8e9ef6710bd8f92d6da4f1a30d3848ab45bc6f7",\n    "779f03b02ec44fbf93f2e11903ba59453387d6116fb77e9030c6b4f1ff3bc63c"\n  ],\n  "source_archive_sha256": "f01ca576b38f72e8aebfda990a5d7e467ccd299cf143dc8fbffa3d82561617fa",\n  "sklearn_version": "1.8.0",\n  "numpy_version": "2.3.5",\n  "pandas_version": "2.2.3",\n  "scope": "Exploratory challenger; excluded 500-1000 Hz ratio; no verified target accuracy",\n  "excluded_features": [\n    "Band_500_1000_Ratio"\n  ]\n}'
PIN = '73c6983af923f6308e5d6c6fc474ebe5dd38359908201b48f744a8c4dd630451'
BASELINE = {'schema_version': 1, 'model': 'LR_full_noise_gain_aug_v1', 'experimental': True, 'features': ['RMS', 'Peak_Amplitude', 'Crest_Factor', 'Zero_Crossing_Rate', 'Spectral_Centroid_Hz', 'Spectral_Bandwidth_Hz', 'Spectral_Entropy', 'Band_0_500_Ratio', 'Band_500_1000_Ratio', 'Band_1000_3000_Ratio', 'Band_3000_6000_Ratio', 'Band_6000_12000_Ratio'], 'window_seconds': 1, 'aggregation_windows': 10, 'threshold': 0.5, 'imputer': [0.00155932637977395, 0.0048647418202554995, 3.0006355219592, 0.0205112713029709, 88.6035093996382, 579.5929022997732, 0.2157184068791948, 0.9871201221274636, 0.0019722626061988, 0.0036245698443543, 0.0027553782980899, 0.0035602782093821003], 'mean': [0.002570213518272306, 0.008078101052464079, 3.0704671580973946, 0.044919502818790244, 344.182136225828, 1035.6224693822733, 0.2537023348876343, 0.946285057634404, 0.003634642366019256, 0.010768045888597118, 0.013408128676932033, 0.025660980704115557], 'scale': [0.0036922994228820428, 0.012705235803514636, 0.36408931752656576, 0.04718559327544242, 521.371361254014, 997.2805490823147, 0.10698202790550487, 0.08434050218153857, 0.004163370146493339, 0.01596044877734653, 0.021843774031102423, 0.043668701752482136], 'coef': [-1.5799598175836809, 1.306107608373781, -0.28015312019062766, -4.2061164114967395, -1.318491819961913, 4.4610455404145135, -2.514210486831285, 0.5104773032382153, 10.475995994870189, -0.5714905328245034, -0.16735943986101326, -2.020369577155005], 'intercept': 3.8105367303207194, 'training_files': 432, 'training_groups': 30, 'training_vectors': 2160, 'training_scenarios': ['clean', 'gain_minus6', 'gain_plus6', 'noise20', 'noise10'], 'source_sha256': ['511bc4b70a52035576acee1da8a6d6e388562059c5e09e20a2c6bea6b4e0279d', 'caee93791f52c414fec35b09c8e9ef6710bd8f92d6da4f1a30d3848ab45bc6f7', '779f03b02ec44fbf93f2e11903ba59453387d6116fb77e9030c6b4f1ff3bc63c'], 'source_archive_sha256': 'f01ca576b38f72e8aebfda990a5d7e467ccd299cf143dc8fbffa3d82561617fa', 'sklearn_version': '1.8.0', 'numpy_version': '2.3.5', 'pandas_version': '2.2.3', 'scope': 'diagnostic only; no verified target accuracy; 24 kHz mono; unfiltered runtime'}
BANDS = [(0,500),(500,1000),(1000,3000),(3000,6000),(6000,12000)]
FEATURES = ['RMS','Peak_Amplitude','Crest_Factor','Zero_Crossing_Rate','Spectral_Centroid_Hz','Spectral_Bandwidth_Hz','Spectral_Entropy'] + [f'Band_{a}_{z}_Ratio' for a,z in BANDS]

def features24(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(24000,) or not np.isfinite(x).all():
        raise ValueError('Expected finite mono 1-second 24 kHz window')
    rms=np.sqrt(np.mean(x*x)); peak=np.max(np.abs(x))
    f,p=welch(x,fs=24000,window='hann',nperseg=1024,noverlap=512,scaling='density')
    total=p.sum(); prob=p/total if total>0 else np.full(len(p),np.nan); c=np.sum(f*prob)
    vals=[rms,peak,peak/max(rms,1e-20),np.mean(np.signbit(x[1:])!=np.signbit(x[:-1])),c,np.sqrt(np.sum((f-c)**2*prob)),-np.sum(prob*np.log2(prob+1e-20))/np.log2(len(prob))]
    vals += [prob[(f>=a)&((f<=z) if z==12000 else (f<z))].sum() for a,z in BANDS]
    return np.array(vals)

class Stream48:
    def __init__(self): self.buf=np.empty(0); self.left=np.empty(0)
    def feed(self,x,final=False):
        self.buf=np.concatenate([self.buf,x]);out=[]
        while len(self.buf)>=48000+(0 if final else 64):
            v=np.concatenate([self.left,self.buf[:48064]])
            y=resample_poly(v,1,2,window=('kaiser',5.0),padtype='constant')
            offset=len(self.left)//2
            out.append(y[offset:offset+24000]);self.left=self.buf[47936:48000].copy();self.buf=self.buf[48000:]
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--device',help='Verified ALSA device e.g. hw:0,0')
    mode.add_argument('--replay-wav',type=Path,help='PCM32 stereo 48 kHz WAV')
    p.add_argument('--channel',type=int,choices=[0,1],required=True)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,default=None)
    a=p.parse_args()
    if a.seconds<10 or a.seconds>3600 or a.seconds%10: p.error('Seconds must be a multiple of 10 from 10 to 3600')
    if a.device and not re.fullmatch(r'(?:plughw|hw):[0-9]+,[0-9]+',a.device):p.error('Use hw:N,N or plughw:N,N')
    if hashlib.sha256(MODEL_BYTES).hexdigest()!=PIN: raise ValueError('Embedded model hash mismatch')
    m=json.loads(MODEL_BYTES)
    if m['features']!=FEATURES or m['aggregation_windows']!=10 or m['threshold']!=.5 or m['window_seconds']!=1:raise ValueError('Incompatible model')
    for k in ['mean','scale','coef','imputer']:
        if np.asarray(m[k]).shape!=(12,) or not np.isfinite(m[k]).all():raise ValueError('Invalid model parameters')
    if min(m['scale'])<=0 or not np.isfinite(m['intercept']):raise ValueError('Invalid model parameters')
    os.umask(0o077)
    out=a.out or Path.home()/'ftl-private-runs'/datetime.now(timezone.utc).strftime('live_%Y%m%d_%H%M%S_%f')
    out.parent.mkdir(parents=True,exist_ok=True);out.mkdir(mode=0o700,exist_ok=False)
    (out/'model_snapshot.json').write_bytes(MODEL_BYTES)
    stream=Stream48();pending=[];frames=windows=blocks=invalid=clips=0;tail=b'';times=[];proc=None;err=None;status='failed';reason=None
    start=time.monotonic(); expected=a.seconds*48000
    with (out/'events.jsonl').open('x') as log:
        def emit(event,**kw):
            log.write(json.dumps(dict(event=event,timestamp_utc=datetime.now(timezone.utc).isoformat(),**kw),allow_nan=False)+'\n');log.flush()
        def feed(raw,final=False):
            nonlocal frames,windows,blocks,invalid,clips,tail
            raw=tail+raw;n=len(raw)//8*8;tail=raw[n:]
            if final and tail:raise RuntimeError('Truncated PCM frame')
            x=np.frombuffer(raw[:n],dtype='<i4').reshape(-1,2)[:,a.channel].astype(float)/2147483648
            frames+=len(x);clips+=int(np.sum(np.abs(x)>=.999))
            for y in stream.feed(x,final=final):
                t=time.perf_counter();v=features24(y);good=np.isfinite(v).all() and np.max(np.abs(y))>0 and not np.any(np.abs(y)>=.999)
                pending.append(v if good else None);windows+=1
                r=None
                if len(pending)==10:
                    blocks+=1;r={'start_second':windows-10,'end_second':windows,'status':'experimental_unvalidated'}
                    if any(z is None for z in pending):invalid+=1;r['status']='invalid_audio'
                    else:
                        med=np.median(pending,axis=0);score=float(expit(((med-np.array(m['mean']))/np.array(m['scale']))@np.array(m['coef'])+m['intercept']))
                        baseline_score=float(expit(((med-np.array(BASELINE['mean']))/np.array(BASELINE['scale']))@np.array(BASELINE['coef'])+BASELINE['intercept']))
                        r.update(score=score,predicted=int(score>=m['threshold']),baseline_score=baseline_score,features=dict(zip(FEATURES,med.tolist())))
                    pending.clear()
                ms=(time.perf_counter()-t)*1000;times.append(ms);emit('window',window=windows,feature_inference_ms=ms)
                if r:
                    emit('diagnostic_block',**r)
                    print(f'\n--- {windows-10}-{windows} s ---',flush=True)
                    if 'score' not in r:print('INVALID AUDIO - no prediction',flush=True)
                    else:
                        print(f"Model score: {r['score']:.6f} | Experimental prediction: "+('POSITIVE MODEL OUTPUT (unverified)' if r['predicted'] else 'NEGATIVE MODEL OUTPUT (unverified)'),flush=True)
                        print(f"Baseline score: {r['baseline_score']:.12g}",flush=True)
                        for k,v in r['features'].items():print(f'  {k}: {v:.8g}',flush=True)
        print('FTL challenger v2 - NOT verified infestation status',flush=True);print(f'Logs: {out}',flush=True)
        emit('start',model_sha256=PIN,device=a.device,channel=a.channel,sample_rate_hz=48000,channels=2,format='S32_LE',requested_seconds=a.seconds)
        try:
            if a.replay_wav:
                with wave.open(str(a.replay_wav),'rb') as w:
                    if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(48000,2,4,'NONE'):raise ValueError('Expected PCM32 stereo 48 kHz WAV')
                    while frames<expected:
                        raw=w.readframes(min(1024,expected-frames))
                        if not raw:raise RuntimeError('WAV shorter than requested duration')
                        feed(raw)
            else:
                err=(out/'capture.stderr').open('xb')
                proc=subprocess.Popen(['arecord','-q','-D',a.device,'-f','S32_LE','-r','48000','-c','2','-t','raw','-d',str(a.seconds)],stdout=subprocess.PIPE,stderr=err,bufsize=0)
                deadline=time.monotonic()+a.seconds+15
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout,selectors.EVENT_READ)
                    while True:
                        remaining=deadline-time.monotonic()
                        if remaining<=0 or not sel.select(min(5.,remaining)):raise TimeoutError('Capture deadline or idle timeout')
                        raw=os.read(proc.stdout.fileno(),8192)
                        if not raw:break
                        feed(raw)
                        if frames>expected:raise RuntimeError('Too many frames')
                rc=proc.wait(timeout=5);err.flush()
                if rc or (out/'capture.stderr').stat().st_size:raise RuntimeError('Capture error; inspect capture.stderr')
            if frames!=expected:raise RuntimeError('Frame count mismatch')
            feed(b'',final=True)
            if windows!=a.seconds or blocks!=a.seconds//10:raise RuntimeError('Window/block count mismatch')
            status='completed_quality_warning' if invalid or clips else 'completed_diagnostic'
        except KeyboardInterrupt:status='interrupted';reason='Operator interrupted';emit('error',message=reason)
        except Exception as e:reason=f'{type(e).__name__}: {e}';emit('error',message=reason)
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdout.close()
            if err:err.close()
            summary=dict(status=status,reason=reason,frames_received=frames,expected_frames=expected,complete_windows=windows,diagnostic_blocks=blocks,invalid_blocks=invalid,raw_near_clip_samples=clips,unprocessed_input_frames=frames-windows*48000,feature_inference_p95_ms=float(np.percentile(times,95)) if times else None,elapsed_s=time.monotonic()-start,diagnostic_only=True)
            emit('summary',**summary);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
    return 0 if status=='completed_diagnostic' else 2

if __name__=='__main__':raise SystemExit(main())
