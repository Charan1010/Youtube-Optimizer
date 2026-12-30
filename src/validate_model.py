"""Validate public-metadata associations. No causal claims or private analytics."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
from features import prepare
from train_baseline import model,score,split

def enhance(df):
    z=prepare(df)
    z['log_duration']=np.log1p(z.duration_seconds)
    z['log_description']=np.log1p(z.description_length)
    return z

def context_model(pack=False):
    num=['log_subscribers','log_age']
    cat=['primary_topic','language']
    if pack:
        num+=['log_duration','title_length','log_description','hashtag_count','tag_count','chapter_markers']
        cat+=['weekday','publish_hour_utc']
    enc=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],sparse_threshold=0)
    return make_pipeline(enc,HistGradientBoostingRegressor(max_iter=125,max_leaf_nodes=15,l2_regularization=5,min_samples_leaf=18,random_state=42))

def text_model():
    enc=ColumnTransformer([('title',TfidfVectorizer(min_df=3,max_features=1200,ngram_range=(1,2)),'title_text'),('description',TfidfVectorizer(min_df=4,max_features=1800),'description_text'),('tags',TfidfVectorizer(min_df=3,max_features=500),'tag_text')])
    return make_pipeline(enc,Ridge(alpha=25.,solver='lsqr'))

class Hybrid:
    """Learn text residual only from out-of-channel predictions."""
    def fit(self,df,y):
        oof=np.empty(len(df))
        for tr,va in GroupKFold(5).split(df,groups=df.channel_id):
            m=context_model(True).fit(df.iloc[tr],y[tr]);oof[va]=m.predict(df.iloc[va])
        self.text=text_model().fit(df,y-oof);self.context=context_model(True).fit(df,y)
        return self
    def predict(self,df):return self.context.predict(df)+self.text.predict(df)

MODELS={'ridge_context':lambda:model(False),'ridge_packaging':lambda:model(True),'hgb_context':lambda:context_model(False),'hgb_metadata':lambda:context_model(True),'hybrid_text':Hybrid}

def cohort_metrics(y,p,test):
    cohort=test.channel_subscribers.to_numpy()
    out={'all':score(y,p)}
    for label,mask in [('under_100',cohort<100),('100_to_999',(cohort>=100)&(cohort<1000)),('under_1000',cohort<1000)]:
        out[label]=score(y[mask],p[mask])
        if mask.any():out[label]['median_prediction_minus_actual_log']=float(np.median(p[mask]-y[mask]))
    return out

def evaluate(train,test):
    y=np.log1p(train.views.to_numpy());t=np.log1p(test.views.to_numpy())
    small=train.channel_subscribers<100
    med=float(np.median(y[small])) if small.any() else float(np.median(y))
    # Compare subgroup predictor to training-only small-channel median.
    out={'small_channel_median_benchmark':cohort_metrics(t,np.repeat(med,len(t)),test)}
    preds={}
    for name,factory in MODELS.items():
        m=factory().fit(train,y);p=np.maximum(0,m.predict(test));out[name]=cohort_metrics(t,p,test);preds[name]=p
    return out,preds

def conformal(train,test,factory):
    # Reserve an independent old-channel calibration split and evaluate empirically on locked recent channels.
    g=GroupShuffleSplit(1,test_size=.25,random_state=73)
    ti,ci=next(g.split(train,groups=train.channel_id));fit,cal=train.iloc[ti],train.iloc[ci]
    m=factory().fit(fit,np.log1p(fit.views.to_numpy()))
    residual=np.abs(np.log1p(cal.views.to_numpy())-np.maximum(0,m.predict(cal)))
    small=cal.channel_subscribers.to_numpy()<100
    if small.sum()<20:return {'eligible':False,'cal_small_n':int(small.sum())}
    r=np.sort(residual[small]);n=len(r);q=float(r[min(n-1,int(np.ceil((n+1)*.9))-1)])
    testsmall=test.channel_subscribers.to_numpy()<100
    pred=np.maximum(0,m.predict(test));yt=np.log1p(test.views.to_numpy())
    return {'eligible':True,'calibration_small_n':int(n),'nominal_coverage':.9,'empirical_test_small_coverage':float(np.mean(np.abs(yt[testsmall]-pred[testsmall])<=q)),'log_radius':q,'multiplicative_radius':float(np.exp(q)),'note':'Chronology shifts violate exchangeability; coverage is empirical not guaranteed.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='reports/validation_v2.json');a=p.parse_args()
    df=enhance(pd.read_csv(a.data).drop_duplicates('video_id'))
    train,test,cut=split(df)
    chrono,preds=evaluate(train,test)
    print('Chronological heldout small:',{k:v['under_100'] for k,v in chrono.items()},flush=True)
    grouped=[]
    # Independent repeated validation, not selection on locked chronological test.
    for i,(tr,te) in enumerate(GroupShuffleSplit(3,test_size=.2,random_state=11).split(df,groups=df.channel_id)):
        scores,_=evaluate(df.iloc[tr],df.iloc[te]);grouped.append(scores);print('Channel split',i+1,flush=True)
    report={'rows':len(df),'train':len(train),'holdout':len(test),'cutoff':cut,'holdout_sub100':int((test.channel_subscribers<100).sum()),'chrono':chrono,'group_splits':grouped,
            'conformal':{n:conformal(train,test,MODELS[n]) for n in ('ridge_packaging','hgb_metadata','hybrid_text')},
            'support_at_35_subs':{'within_20_70':int(df.channel_subscribers.between(20,70).sum()),'within_20_70_age_7_45':int((df.channel_subscribers.between(20,70)&df.age_days.between(7,45)).sum()),'within_20_70_age_7_45_media':int((df.channel_subscribers.between(20,70)&df.age_days.between(7,45)&(df.primary_topic=='media')).sum())}}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
