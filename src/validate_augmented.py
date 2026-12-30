"""Validate augmented benchmark with a truly new channel/temporal holdout.
Raw input files and model predictions on individual historical videos stay local.
"""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from validate_model import enhance,MODELS,cohort_metrics
from train_baseline import split,score

def load_source(path):
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            matches=[n for n in z.namelist() if n.endswith('/small_channel_candidates.csv') or n=='small_channel_candidates.csv']
            if len(matches)!=1:raise ValueError('Expected one small_channel_candidates.csv')
            with z.open(matches[0]) as f:return pd.read_csv(f)
    return pd.read_csv(path)

def clean(df):
    z=df.copy()
    for col in ('video_id','channel_id','published_at','snapshot_at','views','channel_subscribers','duration_seconds','age_days'):
        if col not in z:raise ValueError('Missing '+col)
    pub=pd.to_datetime(z.published_at,utc=True,errors='raise')
    snap=pd.to_datetime(z.snapshot_at,utc=True,errors='raise')
    age=(snap-pub).dt.total_seconds()/86400
    if ((age<0)|~np.isfinite(age)).any():raise ValueError('Invalid age')
    if np.max(np.abs(age-pd.to_numeric(z.age_days)))>.002:raise ValueError('Stored age mismatches snapshot')
    for col in ('views','channel_subscribers','duration_seconds'):
        z[col]=pd.to_numeric(z[col],errors='raise')
        if (z[col]<0).any() or not np.isfinite(z[col]).all():raise ValueError('Invalid '+col)
    if (z.duration_seconds<240).any():raise ValueError('Non-long form video')
    if z.video_id.isna().any() or z.channel_id.isna().any():raise ValueError('Missing identity')
    z['age_days']=age
    z['published_at']=pub
    z['snapshot_at']=snap
    # Repeated snapshots of the same video may disagree on outcomes, but never identity/date.
    for col in ('channel_id','published_at'):
        if (z.groupby('video_id')[col].nunique()>1).any():raise ValueError('Inconsistent '+col)
    return z.sort_values('snapshot_at').drop_duplicates('video_id',keep='last')

def prepare_sources(original,new):
    old=clean(original);recent=clean(new)
    new_only=recent[~recent.channel_id.isin(old.channel_id)]
    merged=clean(pd.concat([old,recent],ignore_index=True))
    if (recent.channel_subscribers>=100).any():raise ValueError('Targeted dataset contains non-small creator')
    return old,recent,new_only,merged

def fresh_split(old,new_only,merged):
    cutoff=new_only.published_at.quantile(.8)
    test=new_only[new_only.published_at>=cutoff].copy()
    train=merged[(merged.published_at<cutoff)&~merged.channel_id.isin(test.channel_id)].copy()
    assert not set(test.channel_id)&set(old.channel_id)
    assert not set(test.channel_id)&set(train.channel_id)
    assert not set(test.video_id)&set(train.video_id)
    assert train.published_at.max()<test.published_at.min()
    return train,test,str(cutoff)

def original_reused_split(old,merged):
    _,test,cutoff=split(old)
    cut=pd.Timestamp(cutoff)
    train=merged[(merged.published_at<cut)&~merged.channel_id.isin(test.channel_id)].copy()
    assert not set(test.channel_id)&set(train.channel_id)
    assert not set(test.video_id)&set(train.video_id)
    return train,test,str(cutoff)

def metrics(y,p,t):
    r=cohort_metrics(y,p,t)
    sub=t.channel_subscribers.between(20,70).to_numpy()
    r['subscribers_20_70']=score(y[sub],p[sub])
    if sub.any():r['subscribers_20_70']['median_prediction_minus_actual_log']=float(np.median(p[sub]-y[sub]))
    return r

def fit_eval(train,test):
    train,test=enhance(train),enhance(test)
    y=np.log1p(train.views.to_numpy());t=np.log1p(test.views.to_numpy())
    sm=train.channel_subscribers.to_numpy()<100
    out={'small_median':metrics(t,np.repeat(np.median(y[sm]),len(t)),test)}
    for name,factory in MODELS.items():
        m=factory().fit(train,y)
        out[name]=metrics(t,np.maximum(0,m.predict(test)),test)
        print('model',name,'small',out[name]['under_100'],flush=True)
    target=test.channel_subscribers.to_numpy()<100
    for name in ('hgb_context','hgb_metadata','hybrid_text'):
        m=MODELS[name]().fit(train[sm],y[sm]);out['small_only_'+name]=metrics(t[target],np.maximum(0,m.predict(test[target])),test[target])
    return out

def calibration(train,test,model_name='hybrid_text'):
    train,test=enhance(train),enhance(test);train=train[train.channel_subscribers<100]
    tr,ca=next(GroupShuffleSplit(1,test_size=.25,random_state=73).split(train,groups=train.channel_id))
    fit,cal=train.iloc[tr],train.iloc[ca];m=MODELS[model_name]().fit(fit,np.log1p(fit.views.to_numpy()))
    res=np.abs(np.log1p(cal.views.to_numpy())-np.maximum(0,m.predict(cal)))
    p=np.maximum(0,m.predict(test));y=np.log1p(test.views.to_numpy())
    report={}
    for label,ca_mask,te_mask in [('under100',cal.channel_subscribers<100,test.channel_subscribers<100),('20_70',cal.channel_subscribers.between(20,70),test.channel_subscribers.between(20,70))]:
        r=np.sort(res[ca_mask]);n=len(r)
        if n<20 or te_mask.sum()<20:report[label]={'eligible':False,'calibration_n':n,'test_n':int(te_mask.sum())};continue
        q=float(r[min(n-1,int(np.ceil((n+1)*.9))-1)])
        report[label]={'eligible':True,'calibration_n':n,'test_n':int(te_mask.sum()),'log_radius':q,'multiplicative_radius':float(np.exp(q)),'empirical_coverage':float(np.mean(np.abs(y[te_mask]-p[te_mask])<=q)),'nominal_coverage':.9}
    return report

def info(train,test,cutoff):
    return {'train_rows':len(train),'train_channels':train.channel_id.nunique(),'test_rows':len(test),'test_channels':test.channel_id.nunique(),'cutoff':cutoff,'test_under100':int((test.channel_subscribers<100).sum()),'test_20_70':int(test.channel_subscribers.between(20,70).sum()),'train_end':str(train.published_at.max()),'test_begin':str(test.published_at.min())}
def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--small',required=True);p.add_argument('--out',default='reports/validation_augmented.json');a=p.parse_args()
    old,new,novel,merged=prepare_sources(load_source(a.original),load_source(a.small))
    tr,te,cut=fresh_split(old,novel,merged)
    print('fresh',info(tr,te,cut),flush=True)
    fresh=fit_eval(tr,te)
    calibr={n:calibration(tr,te,n) for n in ('hgb_context','hgb_metadata','hybrid_text')}
    otr,ote,oc=original_reused_split(old,merged)
    print('original reused',info(otr,ote,oc),flush=True)
    reused=fit_eval(otr,ote)
    support=merged.channel_subscribers.between(20,70)&merged.age_days.between(7,45)
    records=merged[support]
    report={'data':{'old':len(old),'targeted':len(new),'overlap_video_ids':int(new.video_id.isin(old.video_id).sum()),'combined_unique':len(merged),'combined_channels':merged.channel_id.nunique(),'novel_targeted_rows':len(novel),'novel_targeted_channels':novel.channel_id.nunique(),'combined_under100':int((merged.channel_subscribers<100).sum()),'combined_20_70':int(merged.channel_subscribers.between(20,70).sum()),'support_20_70_age7_45':len(records),'support_20_70_age7_45_case_study':int((records.primary_topic=='case_study').sum()),'support_20_70_age7_45_media':int((records.primary_topic=='media').sum()),'snapshot_dates':[str(x) for x in sorted(merged.snapshot_at.unique())]},
    'fresh_external_temporal_holdout':{'split':info(tr,te,cut),'models':fresh,'calibration':calibr},
    'reused_original_temporal_holdout':{'split':info(otr,ote,oc),'models':reused},
    'limitations':['Fresh cohort is newest 20% of videos from entirely new creators; not used in original experiments. Original holdout repeatedly examined, not fresh.','Targeted expansion uses seed channels; topic labels inherited and sample is not random.','No private engagement metrics or outcomes as predictors. Subscriber counts are measured at snapshot, not upload.','Empirical coverage only; chronological shift can invalidate conformal guarantee.','Metrics are associations, not causal response to metadata intervention.']}
    Path(a.out).write_text(json.dumps(report,indent=2))
    print('Saved aggregate',a.out,flush=True)
if __name__=='__main__':main()
