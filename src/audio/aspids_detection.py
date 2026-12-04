import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, balanced_accuracy_score, accuracy_score, f1_score
from sklearn.base import clone

FEATURES=['RMS','Peak_Amplitude','Crest_Factor','Zero_Crossing_Rate','Spectral_Centroid_Hz','Spectral_Bandwidth_Hz','Spectral_Entropy','Band_0_500_Ratio','Band_500_1000_Ratio','Band_1000_3000_Ratio','Band_3000_6000_Ratio','Band_6000_12000_Ratio']
META=['sample_id','session_id','experiment_id','grain_type','insect_presence']

def prepare(m,w,f):
    assert m.shape==(1128,56) and w.shape==(2932,23) and f.shape==(432,17)
    assert m.sample_id.is_unique and f.sample_id.is_unique and not w.duplicated(['sample_id','window_id']).any()
    assert set(m.metadata_version.astype(str))=={'1.1'}
    eligible=m.eligible_for_exploratory_analysis.astype(str).str.lower().eq('true') & m.sensor_channel.eq(4)
    s=m.loc[eligible].copy()
    assert set(s.sample_id)==set(f.sample_id)==set(w.sample_id)
    for key in ['session_id','experiment_id']:
        assert m.groupby(key).split_group_id.nunique().max()==1
    check=['session_id','experiment_id','grain_type','insect_presence','sensor_channel','original_target','noise_condition']
    j=w.merge(s[['sample_id','recording_duration_s']+check],on='sample_id',validate='many_to_one',suffixes=('','_meta'))
    assert len(j)==len(w)
    for k in check: assert j[k].eq(j[k+'_meta']).all(), k
    assert j.window_duration_s.eq(1).all() and j.window_start_s.ge(0).all()
    assert (j.window_start_s+j.window_duration_s<=j.recording_duration_s+1e-8).all()
    a=f.sort_values('sample_id').reset_index(drop=True)
    b=w.groupby(META)[FEATURES].median().reset_index().sort_values('sample_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(a[META],b[META],check_dtype=False)
    np.testing.assert_allclose(a[FEATURES],b[FEATURES],rtol=1e-9,atol=1e-12,equal_nan=True)
    assert not np.isinf(a[FEATURES].to_numpy()).any()
    # Audit reconstructed intervals across all channels/groups.
    times=m[['sample_id','split_group_id','estimated_start','estimated_end']].copy()
    for k in ['estimated_start','estimated_end']: times[k]=pd.to_datetime(times[k],format='mixed',errors='raise')
    assert (times.estimated_end>times.estimated_start).all()
    active=[]
    for r in times.sort_values('estimated_start').itertuples(index=False):
        active=[q for q in active if q.estimated_end>r.estimated_start]
        assert all(q.split_group_id==r.split_group_id for q in active), 'Cross-group interval overlap'
        active.append(r)
    d=a.merge(s[['sample_id','split_group_id']],on='sample_id',validate='one_to_one')
    g=d.groupby('split_group_id').agg(label=('insect_presence','first'),classes=('insect_presence','nunique'),files=('sample_id','size')).reset_index()
    assert g.classes.eq(1).all() and set(g.label)=={0,1}
    neg=g[g.label==0].sort_values('split_group_id'); pos=g[g.label==1].sort_values(['files','split_group_id'],ascending=[False,True])
    assert len(neg)==3 and len(pos)==27
    assignment={group:i for i,group in enumerate(neg.split_group_id,1)}; loads={i:0 for i in [1,2,3]}
    for r in pos.itertuples(index=False):
        k=min(loads,key=lambda i:(loads[i],i)); assignment[r.split_group_id]=k; loads[k]+=r.files
    d['test_fold']=d.split_group_id.map(assignment)
    assert pd.crosstab(d.test_fold,d.insect_presence).reindex(index=[1,2,3],columns=[0,1]).to_numpy().tolist()==[[3,140],[4,139],[7,139]]
    return d

def evaluate(d):
    models={'Dummy':DummyClassifier(strategy='most_frequent')}
    for suffix,weight in [('plain',None),('balanced','balanced')]:
        models['LR_'+suffix]=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight=weight,random_state=42))
        models['RF_'+suffix]=make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight=weight,random_state=42,n_jobs=1))
    rows=[]
    for fold in [1,2,3]:
        tr=d[d.test_fold!=fold]; te=d[d.test_fold==fold]
        assert not set(tr.split_group_id)&set(te.split_group_id)
        assert set(tr.insect_presence)==set(te.insect_presence)=={0,1}
        for name,est in models.items():
            fit=clone(est).fit(tr[FEATURES],tr.insect_presence)
            prob=fit.predict_proba(te[FEATURES])[:,list(fit.classes_).index(1)]
            z=te[META+['split_group_id','test_fold']].copy(); z['model']=name; z['p_presence']=prob; z['predicted']=(prob>=.5).astype(int); rows.append(z)
    p=pd.concat(rows,ignore_index=True)
    assert not p.duplicated(['model','sample_id']).any() and p.groupby('model').size().eq(len(d)).all()
    return p

def score(p):
    y=p.insect_presence; z=p.predicted
    pr,re,f,s=precision_recall_fscore_support(y,z,labels=[0,1],zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    both=y.nunique()==2
    return dict(n=len(p),negative=int(s[0]),positive=int(s[1]),accuracy=accuracy_score(y,z),balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,macro_f1=f1_score(y,z,labels=[0,1],average='macro',zero_division=0) if both else np.nan,precision_0=pr[0],recall_0=re[0] if s[0] else np.nan,f1_0=f[0] if s[0] else np.nan,precision_1=pr[1],recall_1=re[1] if s[1] else np.nan,f1_1=f[1] if s[1] else np.nan,TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def tables(p):
    def summarize(df,keys):
        return pd.DataFrame([{**dict(zip(keys,k if isinstance(k,tuple) else (k,))),**score(v)} for k,v in df.groupby(keys)])
    g=p.groupby(['model','split_group_id','test_fold','insect_presence'],as_index=False).p_presence.mean()
    g['predicted']=(g.p_presence>=.5).astype(int)
    return summarize(p,['model']),summarize(g,['model']),summarize(p,['model','test_fold']),summarize(p,['model','grain_type']),g
