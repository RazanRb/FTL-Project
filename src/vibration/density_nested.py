"""Nested grouped evaluation; all model/feature choices occur inside outer training folds."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,FunctionTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.svm import SVR
from .density import RAW,metrics

def log_features(x):
    z=np.asarray(x,dtype=float).copy()
    z[:,:3]=np.log10(z[:,:3])
    return z

def evaluate_nested(df):
    df=df.reset_index(drop=True).copy()
    X=df[RAW]; y=df.Density; groups=df.Trial
    assert len(df)==159 and groups.nunique()==20
    assert df[RAW+['Trial','Species','Density']].notna().all().all()
    assert np.isfinite(X.to_numpy()).all() and (X>0).all().all()
    assert set(y)=={5,20,40} and not df.ID.duplicated().any()
    transform=['passthrough',FunctionTransformer(log_features,validate=False)]
    pipe=Pipeline([('transform','passthrough'),('scale',StandardScaler()),('reg',Ridge())])
    grids={
        'Ridge':dict(transform=transform,reg=[Ridge()],reg__alpha=[.1,1,10,100]),
        'RF':dict(transform=transform,scale=['passthrough'],reg=[RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=1)],reg__max_depth=[None,4,8],reg__min_samples_leaf=[1,3,5],reg__max_features=[1.0,.75]),
        'GB':dict(transform=transform,scale=['passthrough'],reg=[GradientBoostingRegressor(random_state=42)],reg__n_estimators=[50,100],reg__learning_rate=[.03,.1],reg__max_depth=[1,2],reg__min_samples_leaf=[3,5]),
        'SVR':dict(transform=transform,reg=[SVR()],reg__C=[1,10,50,100],reg__epsilon=[1,3],reg__gamma=['scale',.1])
    }
    # GridSearchCV takes a list of grids: tree grids override scaling, others retain it.
    outer=list(GroupKFold(5).split(X,y,groups))
    records=[]; selections=[]; coverage=[]; candidates=[]
    for fold,(tr,te) in enumerate(outer,1):
        xt,yt,gt=X.iloc[tr],y.iloc[tr],groups.iloc[tr]
        assert not set(gt)&set(groups.iloc[te])
        inner=list(GroupKFold(4).split(xt,yt,gt))
        for a,b in inner:
            assert not set(gt.iloc[a])&set(gt.iloc[b])
        for part,idx in [('train',tr),('test',te)]:
            for (s,d),n in df.iloc[idx].groupby(['Species','Density']).size().items():
                coverage.append(dict(fold=fold,partition=part,Species=s,Density=d,n=n))
        def record(name,est,feat='raw'):
            pred=est.predict(X.iloc[te])
            for i,p in zip(te,pred):
                records.append(dict(row=int(i),fold=fold,Trial=groups.iloc[i],Species=df.Species.iloc[i],Density=y.iloc[i],model=name,feature_set=feat,predicted=float(p)))
        for name,est in [('Dummy',DummyRegressor(strategy='median')),('RF_baseline_raw',RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=1)),('RF_baseline_log',Pipeline([('log',FunctionTransformer(log_features)),('reg',RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=1))]))]:
            record(name,est.fit(xt,yt))
        fitted={}
        for name,grid in grids.items():
            search=GridSearchCV(pipe,grid,scoring='neg_mean_absolute_error',cv=inner,n_jobs=2,refit=True,error_score='raise')
            search.fit(xt,yt)
            fitted[name]=search
            record(name+'_tuned',search.best_estimator_,'inner_selected')
            params={k:repr(v) for k,v in search.best_params_.items()}
            selections.append(dict(fold=fold,family=name,inner_MAE=-search.best_score_,params=json.dumps(params),selected_overall=False))
            for p,s in zip(search.cv_results_['params'],search.cv_results_['mean_test_score']):
                candidates.append(dict(fold=fold,family=name,inner_MAE=-s,params=json.dumps({k:repr(v) for k,v in p.items()})))
        winner=max(fitted,key=lambda n:fitted[n].best_score_)
        selections[-4+list(grids).index(winner)]['selected_overall']=True
        record('Nested_selected',fitted[winner].best_estimator_,'inner_selected')
    pred=pd.DataFrame(records)
    assert pred.groupby('model').row.nunique().eq(len(df)).all()
    assert not pred.duplicated(['model','row']).any()
    return pred,pd.DataFrame(selections),pd.DataFrame(coverage),pd.DataFrame(candidates)
