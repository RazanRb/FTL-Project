"""ASPIDS exploratory preparation, not verified activity labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from .pipeline import read_audio,features
from .advanced import event_features,spectral_features
from .adaptive import adaptive_events

REQUIRED=['sample_id','file_path','file_name','session_id','experiment_id','sensor_channel','grain_type','insect_presence','sampling_rate_hz','channels','bit_depth','recording_duration_s','estimated_start','estimated_end','eligible_for_exploratory_analysis','split_group_id','metadata_version','label_status']
def audit(path):
    d=pd.read_csv(path,dtype={'metadata_version':str,'sample_id':str,'split_group_id':str})
    missing=set(REQUIRED)-set(d)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if d[REQUIRED].isna().any().any(): raise ValueError('Missing required metadata')
    if len(d)!=1128 or not d.sample_id.is_unique or not d.file_path.is_unique: raise ValueError('Unexpected metadata release or duplicate keys')
    if set(d.metadata_version)!={'1.1'}: raise ValueError('Expected v1.1')
    if set(d.insect_presence)!={0,1} or set(d.sensor_channel)!={4,5}: raise ValueError('Unexpected labels or channels')
    if d.insect_presence.value_counts().to_dict()!={1:1094,0:34}: raise ValueError('Unexpected class counts')
    if not (d.sampling_rate_hz.eq(24000)&d.channels.eq(1)&d.bit_depth.eq(24)).all(): raise ValueError('Unexpected audio metadata')
    if d.split_group_id.nunique()!=30: raise ValueError('Unexpected split groups')
    for key in ['session_id','experiment_id']:
        if d.groupby(key).split_group_id.nunique().max()!=1: raise ValueError(f'Group leakage: {key}')
    d['estimated_start']=pd.to_datetime(d.estimated_start,format='mixed',errors='raise')
    d['estimated_end']=pd.to_datetime(d.estimated_end,format='mixed',errors='raise')
    if not (d.estimated_end>d.estimated_start).all(): raise ValueError('Invalid estimated intervals')
    eligible=d.eligible_for_exploratory_analysis.astype(str).str.lower().map({'true':True,'false':False})
    if eligible.isna().any() or eligible.sum()!=865: raise ValueError('Unexpected eligibility flags')
    # Sweep intervals across the entire metadata, not only selected files.
    active=[]; overlaps=[]
    for row in d.sort_values('estimated_start').itertuples(index=False):
        active=[a for a in active if a.estimated_end>row.estimated_start]
        for a in active:
            if a.split_group_id!=row.split_group_id:
                overlaps.append(dict(sample_a=a.sample_id,sample_b=row.sample_id,group_a=a.split_group_id,group_b=row.split_group_id))
        active.append(row)
    subset=d.loc[eligible & d.sensor_channel.eq(4)].copy()
    return d,subset,pd.DataFrame(overlaps,columns=['sample_a','sample_b','group_a','group_b'])

def extract(subset,max_windows=10):
    rows=[]; errors=[]; keys=None
    for row in subset.itertuples(index=False):
        staged=[]
        try:
            fs,raw=wavfile.read(row.resolved_wav_path)
            if fs!=24000 or raw.ndim!=1 or raw.dtype!=np.int32: raise ValueError('Unexpected WAV representation')
            if abs(len(raw)/fs-row.recording_duration_s)>1/fs: raise ValueError('Duration mismatch')
            # scipy represents PCM24 as left-justified int32; header subtype separately audited in metadata.
            fs,x=read_audio(row.resolved_wav_path)
            n=len(x)//fs
            if n<1: raise ValueError('No complete window')
            for k in np.unique(np.linspace(0,n-1,min(n,max_windows),dtype=int)):
                y=x[k*fs:(k+1)*fs]
                _,_,th=adaptive_events(y,fs)
                vals={**features(y,fs),**event_features(y,fs,threshold=th),**spectral_features(y,fs)}
                assert len(vals)==42
                keys=list(vals)
                staged.append(dict(sample_id=row.sample_id,split_group_id=row.split_group_id,session_id=row.session_id,experiment_id=row.experiment_id,grain_type=row.grain_type,insect_presence=row.insect_presence,start_s=int(k),**vals))
            rows.extend(staged)
        except Exception as e:
            errors.append(dict(sample_id=row.sample_id,error=str(e)))
    return pd.DataFrame(rows),pd.DataFrame(errors,columns=['sample_id','error']),keys or []

def aggregate(windows,keys):
    meta=['sample_id','split_group_id','session_id','experiment_id','grain_type','insect_presence']
    return windows.groupby(meta,dropna=False)[keys].median().reset_index()

def coverage(d):
    return d.groupby(['grain_type','insect_presence']).agg(files=('sample_id','nunique'),groups=('split_group_id','nunique')).reset_index()
