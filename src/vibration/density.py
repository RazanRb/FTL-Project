import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

RAW=['Av_Int','Av_Dur','Count','Freq']
LOG=['logInt','logDur','logCount','Freq']
def evaluate(df):
    df=df.copy().reset_index(drop=True)
    assert df[RAW+['Trial','Species','Density']].notna().all().all()
    assert np.isfinite(df[RAW].to_numpy()).all() and (df[RAW]>0).all().all()
    assert set(df.Density)=={5,20,40}
    for raw,log in zip(RAW[:3],LOG[:3]): df[log]=np.log10(df[raw])
    models={'Dummy':DummyRegressor(strategy='median'),'Linear':make_pipeline(StandardScaler(),LinearRegression()),'RandomForest':RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=1)}
    splits=list(GroupKFold(n_splits=5).split(df,df.Density,df.Trial))
    records=[]; coverage=[]
    for fold,(tr,te) in enumerate(splits,1):
        assert not set(df.Trial.iloc[tr]) & set(df.Trial.iloc[te])
        for part,idx in [('train',tr),('test',te)]:
            for (species,density),n in df.iloc[idx].groupby(['Species','Density']).size().items(): coverage.append(dict(fold=fold,partition=part,Species=species,Density=density,n=n))
        for label,cols in [('raw',RAW),('log',LOG)]:
            for name,est in models.items():
                if label=='log' and name=='Dummy': continue
                m=clone(est).fit(df.iloc[tr][cols],df.Density.iloc[tr])
                pred=m.predict(df.iloc[te][cols])
                for i,p in zip(te,pred): records.append(dict(row=int(i),fold=fold,Trial=df.Trial.iloc[i],Species=df.Species.iloc[i],Density=df.Density.iloc[i],model=name,feature_set=label,predicted=float(p)))
    return pd.DataFrame(records),pd.DataFrame(coverage)
def metrics(pred):
    def score(p):
        y=p.Density; z=p.predicted
        return pd.Series(dict(n=len(p),MAE=mean_absolute_error(y,z),RMSE=np.sqrt(mean_squared_error(y,z)),R2=r2_score(y,z) if y.nunique()>1 else np.nan,bias=float(np.mean(z-y))))
    keys=['model','feature_set']
    def table(cols):
        rows=[]
        for k,g in pred.groupby(cols):
            rows.append({**dict(zip(cols,k)),**score(g).to_dict()})
        return pd.DataFrame(rows)
    return table(keys),table(keys+['Species']),table(keys+['Density']),table(keys+['fold'])
