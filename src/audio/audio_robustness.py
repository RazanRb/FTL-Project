"""Paired source stress tests, not independent samples or field validation."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter,sosfilt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score
from .aspids_compat import features24,FEATURES,resample_recording

SETS={'LR_full':FEATURES,'LR_no_crest':[k for k in FEATURES if k!='Crest_Factor'],'LR_spectral':FEATURES[4:],'RF_spectral':FEATURES[4:]}
SOS=butter(4,[500,6000],btype='bandpass',fs=24000,output='sos')
SCENARIOS=['clean','gain_minus6','gain_plus6','noise20','noise10','bandpass','bandpass_noise10']
MARKER='stored-product-insect-database-spidb-aspids/'

def variants(x,key):
    x=np.asarray(x,dtype=float)
    assert x.shape==(24000,) and np.isfinite(x).all()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'little'))
    noise=rng.normal(size=len(x));noise-=noise.mean();noise/=np.sqrt(np.mean(noise**2));rms=np.sqrt(np.mean((x-x.mean())**2))
    if rms<=0:raise ValueError('Undefined AC SNR for constant signal')
    n20=x+noise*rms/10; n10=x+noise*rms/np.sqrt(10)
    # Causal filter, zero state reset per window. No filtfilt or lookahead.
    out={'clean':x,'gain_minus6':x*10**(-6/20),'gain_plus6':x*10**(6/20),'noise20':n20,'noise10':n10,'bandpass':sosfilt(SOS,x),'bandpass_noise10':sosfilt(SOS,n10)}
    if any(not np.isfinite(y).all() or np.max(np.abs(y))>=1 for y in out.values()):
        raise ValueError('Nonfinite or out-of-full-scale transformed samples; do not silently clip/drop')
    return out

def aggregate(v):
    return v.groupby(['sample_id','scenario'],as_index=False)[FEATURES].median()

def gain_tables(w):
    assert np.isfinite(w[FEATURES]).all().all() and (w.RMS>1e-19).all()
    out=[]
    for tag,db in [('clean',0),('gain_minus6',-6),('gain_plus6',6)]:
        a=w[['sample_id']+FEATURES].copy();factor=10**(db/20)
        assert (a.Peak_Amplitude*factor<1).all(), 'Clipping would invalidate algebra'
        a[['RMS','Peak_Amplitude']]*=factor;a['scenario']=tag;out.append(a)
    return aggregate(pd.concat(out,ignore_index=True))

def extract_raw(m,w,root,out):
    root=Path(root).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=m.set_index('sample_id').file_path;rows=[];errors=[]
    assert not w.duplicated(['sample_id','window_id']).any()
    for r in w.itertuples(index=False):
        try:
            path=(root/str(paths.loc[r.sample_id]).split(MARKER,1)[1]).resolve()
            assert path.is_relative_to(root) and path.is_file()
            with sf.SoundFile(path) as a:
                assert a.samplerate==24000 and a.channels==1 and a.subtype=='PCM_24'
                a.seek(round(r.window_start_s*24000));x=a.read(24000,dtype='float64')
            assert len(x)==24000 and r.window_duration_s==1
            base=features24(x);expected=np.array([getattr(r,k) for k in FEATURES])
            np.testing.assert_allclose(list(base.values()),expected,rtol=1e-7,atol=1e-10,equal_nan=False)
            staged=[]
            for tag,y in variants(x,(r.sample_id,r.window_id)).items():
                v=features24(y);assert np.isfinite(list(v.values())).all()
                staged.append(dict(sample_id=r.sample_id,window_id=r.window_id,scenario=tag,**v))
            rows.extend(staged)
        except Exception as e:
            errors.append(dict(sample_id=r.sample_id,window_id=r.window_id,error=str(e)))
    e=pd.DataFrame(errors,columns=['sample_id','window_id','error']);e.to_csv(out/'raw_errors.csv',index=False)
    t=pd.DataFrame(rows,columns=['sample_id','window_id','scenario']+FEATURES)
    t.to_csv(out/'raw_window_features.csv',index=False)
    assert e.empty and len(t)==len(w)*len(SCENARIOS), 'Raw gate failed; inspect raw_errors.csv; no partial evaluation'
    assert not t.duplicated(['sample_id','window_id','scenario']).any()
    expected_keys=set(map(tuple,w[['sample_id','window_id']].to_numpy()))
    for _,q in t.groupby('scenario'):
        assert set(map(tuple,q[['sample_id','window_id']].to_numpy()))==expected_keys
    return aggregate(t)

def target_features(audio):
    rows=[]
    for name in ['quiet_30s.wav','clicks_30s.wav']:
        path=Path(audio)/name;x,fs=sf.read(path,dtype='float64',always_2d=True)
        assert fs==48000 and sf.info(path).subtype=='PCM_32' and x.shape==(1440000,2)
        assert np.all(x[:,1]==0) and np.any(x[:,0]!=0)
        y=resample_recording(x[:,0],fs)
        for i in range(30):
            x=y[i*24000:(i+1)*24000];base=np.array(list(features24(x).values()))
            for tag,z in variants(x,(name,i)).items():
                v=features24(z);assert np.isfinite(list(v.values())).all()
                if tag.startswith('gain'):
                    fac=10**((-6 if 'minus' in tag else 6)/20);expected=base.copy();expected[:2]*=fac
                    np.testing.assert_allclose(list(v.values()),expected,rtol=1e-9,atol=1e-12)
                rows.append(dict(file=name,window=i,scenario=tag,**v))
    return pd.DataFrame(rows)

def models(name):
    if name.startswith('LR'):return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42))
    return make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1))

def evaluate(d,v):
    assert not v.duplicated(['sample_id','scenario']).any()
    scenarios=set(v.scenario);assert {'clean','gain_minus6','gain_plus6'}<=scenarios
    assert all(set(q.sample_id)==set(d.sample_id) for _,q in v.groupby('scenario'))
    a=v.merge(d[['sample_id','split_group_id','test_fold','grain_type','insect_presence']],on='sample_id',validate='many_to_one')
    protocols={'clean_only':['clean'],'gain_aug':['clean','gain_minus6','gain_plus6']}
    if 'noise10' in scenarios:
        assert scenarios==set(SCENARIOS)
        protocols.update(noise_gain_aug=['clean','gain_minus6','gain_plus6','noise20','noise10'],bandpass_only=['bandpass'])
    out=[]
    for fold in [1,2,3]:
        tr=a[a.test_fold!=fold];te=a[a.test_fold==fold]
        assert not set(tr.split_group_id)&set(te.split_group_id)
        for name,cols in SETS.items():
            for protocol,training in protocols.items():
                fit=tr[tr.scenario.isin(training)]
                test=te[te.scenario.isin(['bandpass','bandpass_noise10'])] if protocol=='bandpass_only' else te[~te.scenario.str.startswith('bandpass')]
                assert set(fit.insect_presence)==set(test.insect_presence)=={0,1}
                assert not set(fit.sample_id)&set(test.sample_id)
                est=models(name).fit(fit[cols],fit.insect_presence)
                z=test[['sample_id','split_group_id','test_fold','grain_type','insect_presence','scenario']].copy()
                z['model']=name;z['protocol']=protocol;z['score']=est.predict_proba(test[cols])[:,1];z['predicted']=(z.score>=.5).astype(int);out.append(z)
    p=pd.concat(out,ignore_index=True)
    assert not p.duplicated(['sample_id','scenario','model','protocol']).any()
    assert p.groupby(['scenario','model','protocol']).size().eq(len(d)).all()
    return p

def metrics(p,keys):
    rows=[]
    for k,v in p.groupby(keys):
        y=v.insect_presence;z=v.predicted;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();both=y.nunique()==2
        rows.append(dict(zip(keys,k if isinstance(k,tuple) else (k,)))|dict(n=len(v),TN=tn,FP=fp,FN=fn,TP=tp,balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,macro_f1=f1_score(y,z,labels=[0,1],average='macro',zero_division=0) if both else np.nan,recall_0=tn/(tn+fp) if tn+fp else np.nan,recall_1=tp/(tp+fn) if tp+fn else np.nan,precision_0=tn/(tn+fn) if tn+fn else 0.,precision_1=tp/(tp+fp) if tp+fp else 0.))
    return pd.DataFrame(rows)

def save_evaluation(p,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    keys=['model','protocol','scenario']
    a=metrics(p,keys)
    g=p.groupby(keys+['split_group_id','insect_presence'],as_index=False).score.mean()
    g['predicted']=(g.score>=.5).astype(int)
    gm=metrics(g,keys)
    for name,t in [('file_metrics',a),('group_metrics',gm),('fold_metrics',metrics(p,keys+['test_fold'])),('material_metrics',metrics(p,keys+['grain_type'])),('oof_predictions',p),('group_predictions',g)]:
        t.to_csv(out/f'{name}.csv',index=False)
    return a,gm

def paired_feature_changes(v):
    base=v[v.scenario=='clean'].set_index('sample_id')[FEATURES]
    rows=[]
    for scenario,q in v.groupby('scenario'):
        a=q.set_index('sample_id')[FEATURES].reindex(base.index)-base
        for k in FEATURES:
            rows.append(dict(scenario=scenario,feature=k,median_delta=a[k].median(),median_absolute_delta=a[k].abs().median()))
    return pd.DataFrame(rows)
