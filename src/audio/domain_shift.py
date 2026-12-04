import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.signal import resample_poly
from .aspids_compat import features24, FEATURES

def analyze(train, blocks, model):
    assert model['features']==FEATURES
    x=train[FEATURES].to_numpy(float); b=blocks[FEATURES].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(b).all()
    mu=np.array(model['mean']); sd=np.array(model['scale']); coef=np.array(model['coef'])
    lo,hi=np.quantile(x,[.01,.99],axis=0); mn=x.min(0);mx=x.max(0)
    z=(b-mu)/sd; c=z*coef
    rows=[]
    for i,r in enumerate(blocks.itertuples(index=False)):
        for k,f in enumerate(FEATURES):
            rows.append(dict(file=r.file,block=r.block,feature=f,value=b[i,k],train_min=mn[k],train_p01=lo[k],train_median=np.median(x[:,k]),train_p99=hi[k],train_max=mx[k],z=z[i,k],contribution=c[i,k],outside_98=bool(b[i,k]<lo[k] or b[i,k]>hi[k]),outside_range=bool(b[i,k]<mn[k] or b[i,k]>mx[k])))
    detail=pd.DataFrame(rows)
    scores=blocks[['file','block']].copy();scores['logit']=c.sum(1)+model['intercept'];scores['score']=expit(scores.logit);scores['outside_range']=((b<mn)|(b>mx)).sum(1);scores['outside_98']=((b<lo)|(b>hi)).sum(1)
    # Counterfactual diagnostic only, not a valid new signal/model.
    scores['clipped_logit']=((np.clip(b,mn,mx)-mu)/sd)@coef+model['intercept'];scores['clipped_score']=expit(scores.clipped_logit)
    return detail,scores

def blocks_from_audio(x):
    y=resample_poly(x,1,2,window=('kaiser',5.0),padtype='constant')
    rows=[]
    for i in range(len(y)//24000):
        rows.append(features24(y[i*24000:(i+1)*24000]))
    a=pd.DataFrame(rows,columns=FEATURES); assert np.isfinite(a.to_numpy()).all()
    a['block']=np.arange(len(a))//10+1
    return a.iloc[:len(a)//10*10].groupby('block')[FEATURES].median().reset_index()
