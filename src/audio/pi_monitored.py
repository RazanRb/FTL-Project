"""Bounded, local-only diagnostic capture/replay; never an infestation alarm."""
import argparse, hashlib, json, os, platform, re, selectors, subprocess, sys, time, wave
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy
from .deployment_runtime import Detector, Stream48

PIN='d0afca0be6c035a2df1ec029a25c3bf0a4bceb985190efb3e21e348d6f7ad491'
FS=48000

def utc(): return datetime.now(timezone.utc).isoformat()
def rss_kib():
    try:
        return int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')))
    except (OSError,StopIteration,ValueError): return None

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--expected-sha256',default=PIN)
    p.add_argument('--channel',required=True,type=int,choices=[0,1]);p.add_argument('--out',required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--device');mode.add_argument('--replay-wav')
    p.add_argument('--seconds',type=int,default=60)
    a=p.parse_args(argv)
    if not 1<=a.seconds<=3600 or not re.fullmatch('[a-fA-F0-9]{64}',a.expected_sha256):p.error('Invalid duration or SHA256')
    if a.device and not re.fullmatch(r'(?:plughw|hw):[0-9]+,[0-9]+',a.device):p.error('Use verified ALSA hw:N,N or plughw:N,N')
    os.umask(0o077);out=Path(a.out);out.mkdir(mode=0o700,parents=False,exist_ok=False)
    started=time.monotonic();cpu0=time.process_time();last_t=started;last_cpu=cpu0
    frames=0;windows=0;blocks=0;invalid=0;raw_clip=0;peak=0.;tail=b'';times=[];resample_times=[];rss=[];status='failed';reason=None;proc=None;err=None;stream=None;det=None;expected=None;capture_rc=None;stderr_bytes=0
    with (out/'events.jsonl').open('x') as log:
        def emit(event,**fields):
            log.write(json.dumps(dict(timestamp_utc=utc(),event=event,elapsed_s=time.monotonic()-started) | fields,allow_nan=False)+'\n');log.flush()
        def consume(items):
            nonlocal windows,blocks,invalid,last_t,last_cpu
            for y in items:
                t=time.perf_counter();r=det.push(y);ms=(time.perf_counter()-t)*1000;times.append(ms);windows+=1
                now=time.monotonic();cpu=time.process_time();mem=rss_kib();rss.append(mem)
                emit('window',window=windows,feature_inference_ms=ms,python_cpu_pct_one_core=100*(cpu-last_cpu)/max(now-last_t,1e-9),python_rss_kib=mem,raw_frames_received=frames)
                last_t=now;last_cpu=cpu
                if r is not None:
                    blocks+=1;invalid+=int(r['status']=='invalid_audio');emit('diagnostic_block',**r)
        def feed(raw,final=False):
            nonlocal frames,raw_clip,peak,tail
            raw=tail+raw;n=len(raw)//8*8;tail=raw[n:]
            x=np.frombuffer(raw[:n],dtype='<i4').reshape(-1,2)[:,a.channel].astype(float)/2147483648
            frames+=len(x);raw_clip+=int(np.sum(np.abs(x)>=.999));peak=max(peak,float(np.max(np.abs(x))) if len(x) else 0.)
            if final and tail:raise RuntimeError('Truncated PCM frame')
            t=time.perf_counter();items=stream.feed(x,final=final);resample_times.append((time.perf_counter()-t)*1000);consume(items)
        try:
            with Path(a.model).open('rb') as f: data=f.read(65537)
            if len(data)>65536:raise ValueError('Audio model too large')
            digest=hashlib.sha256(data).hexdigest()
            if digest!=a.expected_sha256.lower():raise ValueError('Model SHA256 mismatch')
            snapshot=out/'model_snapshot.json';snapshot.write_bytes(data);det=Detector(snapshot);stream=Stream48()
            emit('start',mode='capture' if a.device else 'replay',model_sha256=digest,model_name=det.model['model'],device=a.device,channel=a.channel,sample_rate_hz=FS,channels=2,format='S32_LE',requested_seconds=a.seconds,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),diagnostic_only=True)
            if a.replay_wav:
                with wave.open(a.replay_wav,'rb') as w:
                    if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(FS,2,4,'NONE'):raise ValueError('Expected PCM32 48k stereo WAV')
                    expected=min(w.getnframes(),a.seconds*FS)
                    while frames<expected:
                        raw=w.readframes(min(1024,expected-frames))
                        if not raw:raise RuntimeError('Unexpected replay EOF')
                        feed(raw)
            else:
                expected=a.seconds*FS;err=(out/'capture.stderr').open('xb')
                proc=subprocess.Popen(['arecord','-q','-D',a.device,'-f','S32_LE','-r',str(FS),'-c','2','-t','raw','-d',str(a.seconds)],stdout=subprocess.PIPE,stderr=err,bufsize=0)
                deadline=time.monotonic()+a.seconds+15
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout,selectors.EVENT_READ)
                    while True:
                        remaining=deadline-time.monotonic()
                        if remaining<=0 or not sel.select(min(5.,remaining)):raise TimeoutError('Capture deadline or idle timeout')
                        raw=os.read(proc.stdout.fileno(),8192)
                        if not raw:break
                        feed(raw)
                        if frames>expected:raise RuntimeError('Capture exceeded requested frames')
                capture_rc=proc.wait(timeout=5);err.flush();stderr_bytes=(out/'capture.stderr').stat().st_size
                if capture_rc or stderr_bytes:raise RuntimeError('Capture returned error or stderr; inspect capture.stderr')
            if frames!=expected:raise RuntimeError('Frame count mismatch')
            feed(b'',final=True)
            if windows!=frames//FS or blocks!=windows//10:raise RuntimeError('Window/block accounting mismatch')
            status='completed_diagnostic' if not invalid and not raw_clip and peak>0 else 'completed_quality_warning'
        except KeyboardInterrupt:
            status='interrupted';reason='Operator interrupted; incomplete block discarded';emit('error',message=reason)
        except Exception as e:
            reason=f'{type(e).__name__}: {e}';emit('error',message=reason)
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                capture_rc=proc.returncode
                proc.stdout.close()
            if err is not None:err.close();stderr_bytes=(out/'capture.stderr').stat().st_size
            elapsed=time.monotonic()-started
            summary=dict(status=status,reason=reason,mode='capture' if a.device else 'replay',expected_frames=expected,frames_received=frames,complete_windows=windows,diagnostic_blocks=blocks,invalid_blocks=invalid,discarded_complete_windows=windows%10,unprocessed_input_frames=frames-windows*FS,partial_frame_bytes=len(tail),raw_near_clip_samples=raw_clip,raw_peak=peak,elapsed_s=elapsed,python_cpu_pct_one_core=100*(time.process_time()-cpu0)/max(elapsed,1e-9),peak_sampled_python_rss_kib=max([x for x in rss if x is not None],default=None),feature_inference_p95_ms=float(np.percentile(times,95)) if times else None,feature_inference_max_ms=max(times,default=None),resample_chunk_p95_ms=float(np.percentile(resample_times,95)) if resample_times else None,capture_returncode=capture_rc,capture_stderr_bytes=stderr_bytes,diagnostic_only=True)
            emit('summary',**summary);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,allow_nan=False),flush=True)
    return 0 if status=='completed_diagnostic' else 2

if __name__=='__main__':sys.exit(main())
