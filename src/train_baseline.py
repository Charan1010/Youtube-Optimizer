"""Fit baseline models and validate against newer, unseen creator channels."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import mean_absolute_error,r2_score
from features import prepare

def model(packaging=False):
    num=['log_subscribers','log_age']
    cat=['primary_topic','language']
    transformers=[]
    if packaging:
        num+=['duration_seconds','title_length','description_length','hashtag_count','tag_count','chapter_markers']
        cat+=['weekday','publish_hour_utc']
        transformers += [('title',TfidfVectorizer(min_df=3,max_features=1000,ngram_range=(1,2)), 'title_text'),
                         ('description',TfidfVectorizer(min_df=4,max_features=1200), 'description_text'),
                         ('tags',TfidfVectorizer(min_df=3,max_features=400), 'tag_text')]
    transformers += [('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
                     ('categorical',OneHotEncoder(handle_unknown='ignore'),cat)]
    return make_pipeline(ColumnTransformer(transformers),Ridge(alpha=30.,solver='lsqr'))

def score(y,p):
    if len(y)<2:return {'n':int(len(y))}
    return {'n':int(len(y)), 'mae_log1p':float(mean_absolute_error(y,p)), 'r2_log1p':float(r2_score(y,p)), 'median_error_factor':float(np.exp(np.median(np.abs(y-p))))}

def split(df):
    cutoff=pd.to_datetime(df.published_at,utc=True).quantile(.8)
    hold=pd.to_datetime(df.published_at,utc=True)>=cutoff
    test=df[hold].copy()
    train=df[~hold & ~df.channel_id.isin(test.channel_id)].copy()
    assert not set(train.channel_id)&set(test.channel_id)
    return train,test,str(cutoff)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='reports/baseline.json');a=p.parse_args()
    df=pd.read_csv(a.data).drop_duplicates('video_id')
    df=prepare(df);train,test,cutoff=split(df)
    if min(len(train),len(test))<30:raise SystemExit('Insufficient rows for holdout')
    yt=np.log1p(train.views.to_numpy());yv=np.log1p(test.views.to_numpy())
    small=test.channel_subscribers.to_numpy()<100
    report={'rows':len(df),'train':len(train),'test':len(test),'cutoff':cutoff,'test_under_100_subs':int(sum(small)),'models':{},'learning_curve':[],'limitations':['No visual features, hook/pacing annotations or private CTR/retention.','Snapshot subscriber count is not historical. Log views conditioned on age are not actual fixed-horizon views.','One locked holdout comparison, no causal claims.']}
    for name,pkg in [('context_only',False),('metadata_packaging',True)]:
        m=model(pkg);m.fit(train,yt);pred=m.predict(test)
        report['models'][name]={'all':score(yv,pred),'under_100_subs':score(yv[small],pred[small])}
    rng=np.random.default_rng(42);groups=rng.permutation(train.channel_id.unique())
    for frac in (.25,.5,.75,1.):
        sub=train[train.channel_id.isin(groups[:max(1,round(len(groups)*frac))])]
        m=model(True);m.fit(sub,np.log1p(sub.views));report['learning_curve'].append({'train_rows':len(sub),**score(yv,m.predict(test))})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()

