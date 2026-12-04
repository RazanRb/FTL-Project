import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from .aspids_detection import FEATURES,META,score

def analyze(d,p):
    gm=d.groupby(['split_group_id','grain_type','insect_presence'])[FEATURES].median().reset_index()
    desc=gm.groupby(['grain_type','insect_presence'])[FEATURES].median().reset_index()
    support=d.groupby(['grain_type','insect_presence']).agg(files=('sample_id','size'),groups=('split_group_id','nunique')).reset_index()
    desc=desc.merge(support,on=['grain_type','insect_presence'],validate='one_to_one')
    mat=pd.DataFrame([dict(model=k[0],grain_type=k[1],**score(v)) for k,v in p.groupby(['model','grain_type'])])
    out=[]
    for fold in [1,2,3]:
        tr=d[d.test_fold!=fold];te=d[d.test_fold==fold]
        est=make_pipeline(OneHotEncoder(handle_unknown='ignore'),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42))
        est.fit(tr[['grain_type']],tr.insect_presence)
        z=te[META+['split_group_id','test_fold']].copy();z['p_presence']=est.predict_proba(te[['grain_type']])[:,1];z['predicted']=(z.p_presence>=.5).astype(int);z['model']='material_only';out.append(z)
    proxy=pd.concat(out,ignore_index=True)
    pos=d[d.insect_presence==1].copy()
    eligible=[k for k,v in pos.groupby('grain_type') if v.split_group_id.nunique()>=2 and all((v.test_fold!=i).any() for i in [1,2,3])]
    pos=pos[pos.grain_type.isin(eligible)]
    probes=[]
    for fold in [1,2,3]:
        tr=pos[pos.test_fold!=fold];te=pos[pos.test_fold==fold]
        assert not set(tr.split_group_id)&set(te.split_group_id)
        assert set(te.grain_type)<=set(tr.grain_type)
        if te.empty: continue
        for name,est in [('Dummy',DummyClassifier(strategy='most_frequent')),('RF',make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1)))]:
            z=te[['sample_id','split_group_id','test_fold','grain_type']].copy();z['model']=name;z['predicted_material']=est.fit(tr[FEATURES],tr.grain_type).predict(te[FEATURES]);probes.append(z)
    probe=pd.concat(probes,ignore_index=True)
    probe_metrics=pd.DataFrame([dict(model=k,n=len(v),accuracy=accuracy_score(v.grain_type,v.predicted_material),balanced_accuracy=balanced_accuracy_score(v.grain_type,v.predicted_material),macro_f1=f1_score(v.grain_type,v.predicted_material,average='macro',zero_division=0)) for k,v in probe.groupby('model')])
    sub=d[d.grain_type.isin(['Rice','Corn Flakes'])]; sens=[];cov=[]
    for fold in [1,2,3]:
        tr=sub[sub.test_fold!=fold];te=sub[sub.test_fold==fold]
        assert not set(tr.split_group_id)&set(te.split_group_id)
        cov.append(dict(fold=fold,train_negative=int((tr.insect_presence==0).sum()),test_negative=int((te.insect_presence==0).sum()),train_positive=int((tr.insect_presence==1).sum()),test_positive=int((te.insect_presence==1).sum())))
        assert set(tr.insect_presence)=={0,1}
        for name,est in [('LR_balanced',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42))),('RF_plain',make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=1)))]:
            z=te[META+['split_group_id','test_fold']].copy();z['model']=name;z['p_presence']=est.fit(tr[FEATURES],tr.insect_presence).predict_proba(te[FEATURES])[:,1];z['predicted']=(z.p_presence>=.5).astype(int);sens.append(z)
    restricted=pd.concat(sens,ignore_index=True)
    full=p[p.sample_id.isin(sub.sample_id)&p.model.isin(['LR_balanced','RF_plain'])]
    compare=pd.DataFrame([dict(training=tag,model=k,**score(v)) for tag,q in [('all_materials',full),('rice_corn_only',restricted)] for k,v in q.groupby('model')])
    return dict(support=support,group_feature_medians=desc,material_metrics=mat,material_proxy_predictions=proxy,material_proxy_metrics=pd.DataFrame([score(proxy)]),probe_predictions=probe,probe_metrics=probe_metrics,sensitivity_predictions=restricted,sensitivity_comparison=compare,sensitivity_coverage=pd.DataFrame(cov))
