"""Experimental model export; numerical parity is not external validation."""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

FEATURES=['RMS','Peak_Amplitude','Crest_Factor','Zero_Crossing_Rate','Spectral_Centroid_Hz','Spectral_Bandwidth_Hz','Spectral_Entropy','Band_0_500_Ratio','Band_500_1000_Ratio','Band_1000_3000_Ratio','Band_3000_6000_Ratio','Band_6000_12000_Ratio']
RAW=['Av_Int','Av_Dur','Count','Freq']
SCENARIOS=['clean','gain_minus6','gain_plus6','noise20','noise10']
ARCHIVE_SHA='f01ca576b38f72e8aebfda990a5d7e467ccd299cf143dc8fbffa3d82561617fa'
SOURCE_SHA=['511bc4b70a52035576acee1da8a6d6e388562059c5e09e20a2c6bea6b4e0279d','caee93791f52c414fec35b09c8e9ef6710bd8f92d6da4f1a30d3848ab45bc6f7','779f03b02ec44fbf93f2e11903ba59453387d6116fb77e9030c6b4f1ff3bc63c']
USDA_BLOB='2440652c1a0e85ae019841749e4cd626131b466a'
USDA_PROJECTION_SHA='faae8887290f1f50de3f23f921b86cc649148bc67246d56e2aa02754c67ca4a8'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def git_blob(data):return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
def write_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def load_audio(paths,archive):
    if [sha(p) for p in paths]!=SOURCE_SHA or sha(archive)!=ARCHIVE_SHA:raise ValueError('Source hash mismatch')
    m,w,f=[pd.read_csv(p) for p in paths]
    assert (m.shape,w.shape,f.shape)==((1128,56),(2932,23),(432,17))
    s=m[m.eligible_for_exploratory_analysis.astype(str).str.lower().eq('true') & m.sensor_channel.eq(4)]
    assert s.sample_id.is_unique and f.sample_id.is_unique and set(s.sample_id)==set(f.sample_id)==set(w.sample_id)
    assert not w.duplicated(['sample_id','window_id']).any()
    assert s.insect_presence.value_counts().to_dict()=={1:418,0:14}
    assert s.split_group_id.nunique()==30 and s.groupby('split_group_id').insect_presence.nunique().eq(1).all()
    assert f.set_index('sample_id').insect_presence.sort_index().equals(s.set_index('sample_id').insect_presence.sort_index())
    with zipfile.ZipFile(archive) as z:
        config=json.loads(z.read('config.json'))
        assert config['source_sha256']==SOURCE_SHA and config['feature_sets']['LR_full']==FEATURES
        assert pd.read_csv(z.open('raw/raw_errors.csv')).empty
        v=pd.read_csv(z.open('raw/file_variants.csv'));r=pd.read_csv(z.open('raw/raw_window_features.csv'))
    all_scenarios=set(SCENARIOS+['bandpass','bandpass_noise10'])
    assert len(r)==20524 and len(v)==3024 and set(r.scenario)==set(v.scenario)==all_scenarios
    assert not r.duplicated(['sample_id','window_id','scenario']).any() and not v.duplicated(['sample_id','scenario']).any()
    for _,q in r.groupby('scenario'):
        assert set(map(tuple,q[['sample_id','window_id']].to_numpy()))==set(map(tuple,w[['sample_id','window_id']].to_numpy()))
    assert np.isfinite(r[FEATURES]).all().all() and np.isfinite(v[FEATURES]).all().all()
    clean=r[r.scenario=='clean'].set_index(['sample_id','window_id']).sort_index()
    np.testing.assert_allclose(clean[FEATURES],w.set_index(['sample_id','window_id']).sort_index()[FEATURES],rtol=1e-7,atol=1e-10)
    a=r.groupby(['sample_id','scenario'])[FEATURES].median().sort_index();b=v.set_index(['sample_id','scenario']).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(a,b[FEATURES],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(b.xs('clean',level='scenario')[FEATURES],f.set_index('sample_id').sort_index()[FEATURES],rtol=1e-7,atol=1e-10)
    d=v[v.scenario.isin(SCENARIOS)].merge(s[['sample_id','insect_presence','split_group_id']],on='sample_id',validate='many_to_one').sort_values(['sample_id','scenario']).reset_index(drop=True)
    assert len(d)==2160 and d.groupby('sample_id').size().eq(5).all() and d.insect_presence.value_counts().to_dict()=={1:2090,0:70}
    return d

def fit_audio(d):
    est=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42)).fit(d[FEATURES],d.insect_presence)
    im,sc,lr=[s[1] for s in est.steps];assert list(lr.classes_)==[0,1] and lr.n_iter_.max()<2000
    model=dict(schema_version=1,model='LR_full_noise_gain_aug_v1',experimental=True,features=FEATURES,window_seconds=1,aggregation_windows=10,threshold=.5,imputer=im.statistics_.tolist(),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),training_files=432,training_groups=30,training_vectors=len(d),training_scenarios=SCENARIOS,source_sha256=SOURCE_SHA,source_archive_sha256=ARCHIVE_SHA,sklearn_version=sklearn.__version__,numpy_version=np.__version__,pandas_version=pd.__version__,scope='diagnostic only; no verified target accuracy; 24 kHz mono; unfiltered runtime')
    return est,model

def audio_predict(model,frame):
    if model['schema_version']!=1 or model['features']!=FEATURES or model['threshold']!=.5 or list(frame.columns)!=FEATURES:raise ValueError('Audio schema/order mismatch')
    x=frame.to_numpy(float)
    if not np.isfinite(x).all():raise ValueError('Invalid audio vector')
    return expit(((x-np.array(model['mean']))/np.array(model['scale']))@np.array(model['coef'])+model['intercept'])

def load_usda(path,projection=False):
    data=Path(path).read_bytes()
    cols=['Trial','Species','Density']+RAW
    if projection:
        if hashlib.sha256(data).hexdigest()!=USDA_PROJECTION_SHA:raise ValueError('Projection hash mismatch')
        d=pd.read_csv(path,header=None,names=cols)
    else:
        if git_blob(data)!=USDA_BLOB:raise ValueError('USDA source Git blob mismatch')
        d=pd.read_csv(path)
        assert d.ID.is_unique and not d.duplicated().any()
    assert len(d)==159 and d.Trial.nunique()==20 and d.Density.value_counts().to_dict()=={40:58,20:56,5:45}
    assert d[cols].notna().all().all() and np.isfinite(d[RAW]).all().all() and (d[RAW]>0).all().all()
    return d

def fit_density(d):
    est=RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=1).fit(d[RAW],d.Density)
    trees=[]
    for e in est.estimators_:
        t=e.tree_;trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=t.value[:,0,0].tolist()))
    model=dict(schema_version=1,model='RF_baseline_raw_v1',experimental=True,features=RAW,units=['s','s','pulse count','kHz'],output_unit='insects/kg',training_rows=159,training_groups=20,training_levels=[5,20,40],n_estimators=200,min_samples_leaf=3,random_state=42,source_git_blob=USDA_BLOB,source_projection_sha256=USDA_PROJECTION_SHA,sklearn_version=sklearn.__version__,numpy_version=np.__version__,pandas_version=pd.__version__,scope='USDA whole-wheat calculated vibration features only; no zero-density or microphone inference',feature_min=d[RAW].min().tolist(),feature_max=d[RAW].max().tolist(),trees=trees)
    return est,model

def density_predict(model,frame):
    if model['schema_version']!=1 or model['features']!=RAW or list(frame.columns)!=RAW or len(model['trees'])!=200:raise ValueError('Density schema/order mismatch')
    x=frame.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or (x<=0).any():raise ValueError('Invalid vibration features')
    pred=np.zeros(len(x),dtype=float)
    for t in model['trees']:
        left,right,feature,threshold,value=[np.asarray(t[k]) for k in ['left','right','feature','threshold','value']]
        if not len(left) or not (len(left)==len(right)==len(feature)==len(threshold)==len(value)):raise ValueError('Invalid tree')
        for i,row in enumerate(x):
            node=0
            for _ in range(len(left)):
                if left[node]==-1:
                    pred[i]+=value[node];break
                node=int(left[node] if float(row[feature[node]])<=threshold[node] else right[node])
                if not 0<=node<len(left):raise ValueError('Invalid child')
            else:raise ValueError('Cyclic tree')
    return pred/len(model['trees'])

def validate_exports(d,u,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ae,am=fit_audio(d);de,dm=fit_density(u)
    ap=out/'aspids_lr_augmented_experimental.json';dp=out/'usda_rf_density_experimental.json'
    write_json(ap,am);dp.write_text(json.dumps(dm,separators=(',',':'),allow_nan=False)+'\n')
    ar=json.loads(ap.read_text());dr=json.loads(dp.read_text())
    x=d[FEATURES];y=u[RAW];a0=ae.predict_proba(x)[:,1];a1=audio_predict(ar,x)
    d0=de.predict(y);d1=density_predict(dr,y)
    np.testing.assert_allclose(a0,a1,rtol=1e-12,atol=1e-12)
    np.testing.assert_array_equal(a0>=.5,a1>=.5)
    np.testing.assert_allclose(d0,d1,rtol=1e-12,atol=1e-12)
    rng=np.random.default_rng(42);q=pd.DataFrame(rng.uniform(u[RAW].min().to_numpy(),u[RAW].max().to_numpy(),size=(100,4)),columns=RAW)
    np.testing.assert_allclose(de.predict(q),density_predict(dr,q),rtol=1e-12,atol=1e-12)
    for fn,m,frame in [(audio_predict,ar,x),(density_predict,dr,y)]:
        for bad in [frame.iloc[:1,::-1],frame.iloc[:1].assign(**{frame.columns[0]:np.nan})]:
            try:fn(m,bad)
            except ValueError:pass
            else:raise AssertionError('Invalid input accepted')
    report=dict(status='numerical_parity_passed_not_external_accuracy',audio_vectors=len(x),audio_max_abs_error=float(np.max(abs(a0-a1))),audio_class_agreement=int(np.sum((a0>=.5)==(a1>=.5))),density_rows=len(y),density_max_abs_error=float(np.max(abs(d0-d1))),density_synthetic_vectors=len(q),density_synthetic_max_abs_error=float(np.max(abs(de.predict(q)-density_predict(dr,q)))),invalid_input_checks=4,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,artifacts={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in [ap,dp]})
    write_json(out/'export_validation.json',report)
    return report
