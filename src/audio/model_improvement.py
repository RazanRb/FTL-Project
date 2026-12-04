import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score
FEATURES=['RMS','Peak_Amplitude','Crest_Factor','Zero_Crossing_Rate','Spectral_Centroid_Hz','Spectral_Bandwidth_Hz','Spectral_Entropy','Band_0_500_Ratio','Band_500_1000_Ratio','Band_1000_3000_Ratio','Band_3000_6000_Ratio','Band_6000_12000_Ratio']
SETS={'full':FEATURES,'no_zcr':[x for x in FEATURES if x!='Zero_Crossing_Rate'],'no_crest':[x for x in FEATURES if x!='Crest_Factor'],'no_both':[x for x in FEATURES if x not in ['Zero_Crossing_Rate','Crest_Factor']],'spectral':FEATURES[4:],'select6':FEATURES}
META=['sample_id','split_group_id','test_fold','grain_type','insect_presence']
def run(d):
    rows=[]; selections=[]
    for fold in [1,2,3]:
        tr=d[d.test_fold!=fold];te=d[d.test_fold==fold]
        assert not set(tr.split_group_id)&set(te.split_group_id)
        assert set(tr.insect_presence)==set(te.insect_presence)=={0,1}
        for name,cols in SETS.items():
            for alg in ['LR_balanced','RF_plain','RF_balanced']:
                steps=[SimpleImputer(strategy='median')]
                if name=='select6':steps.append(SelectKBest(f_classif,k=6))
                if alg=='LR_balanced':steps.extend([StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42)])
                else:steps.append(RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced' if alg=='RF_balanced' else None,random_state=42,n_jobs=1))
                est=make_pipeline(*steps).fit(tr[cols],tr.insect_presence)
                chosen=np.array(cols)[est.named_steps['selectkbest'].get_support()].tolist() if name=='select6' else cols
                selections.append(dict(fold=fold,model=alg,feature_set=name,features=';'.join(chosen)))
                z=te[META].copy();z['model']=alg;z['feature_set']=name;z['p_presence']=est.predict_proba(te[cols])[:,1];z['predicted']=(z.p_presence>=.5).astype(int);rows.append(z)
    p=pd.concat(rows,ignore_index=True)
    assert len(p)==432*18 and not p.duplicated(['model','feature_set','sample_id']).any()
    return p,pd.DataFrame(selections)
def metrics(p,keys):
    rows=[]
    for k,v in p.groupby(keys):
        y=v.insect_presence;z=v.predicted;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();both=y.nunique()==2
        rows.append(dict(zip(keys,k if isinstance(k,tuple) else (k,)))|dict(n=len(v),negative=int(tn+fp),positive=int(tp+fn),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),accuracy=(tn+tp)/len(v),balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,macro_f1=f1_score(y,z,labels=[0,1],average='macro',zero_division=0) if both else np.nan,recall_0=tn/(tn+fp) if tn+fp else np.nan,recall_1=tp/(tp+fn) if tp+fn else np.nan,precision_0=tn/(tn+fn) if tn+fn else 0.,precision_1=tp/(tp+fp) if tp+fp else 0.))
    return pd.DataFrame(rows)
