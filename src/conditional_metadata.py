"""Empirical context-matched packaging: no synthetic training rows or grid enumeration.

Learn joint metadata-feature patterns from historical small creator rows, then
sample legitimate user-authorized text decisions conditional on those patterns.
Outputs are exploratory, never causal response or engagement forecasts.
"""
import argparse,itertools,json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from validate_augmented import load_source,prepare_sources,fresh_split
from validate_model import enhance,MODELS
from score_candidate_metadata import TITLES,OPENINGS,END,TAG_SETS,HASHTAGS

def matched_support(train,sub=35,age=30,duration=928.433):
    # Predeclared window; do not change after seeing the outcomes.
    s=train[train.channel_subscribers.between(max(0,sub-15),sub+35)&train.age_days.between(max(1,age-23),age+15)&train.duration_seconds.between(duration*.646,duration*1.94)].copy()
    if len(s)<30 or s.channel_id.nunique()<10:
        raise ValueError('Insufficient historical matched context; no conditional sampling')
    return s

def shape(z):
    return np.column_stack([z.title_length,np.log1p(z.description_length),np.log1p(z.tag_count),np.log1p(z.hashtag_count),np.log1p(z.chapter_markers)])

def cfg_values(cfg):
    cfg=cfg or {}
    return (cfg.get('titles',TITLES),cfg.get('openings',OPENINGS),cfg.get('fixed_body',END),cfg.get('tag_sets',TAG_SETS),cfg.get('hashtags',HASHTAGS))

def sample_packages(train,draws=5000,seed=42,sub=35,age=30,duration=928.433,topic='case_study',publish='2027-01-02T12:00:00Z',cfg=None):
    s=enhance(matched_support(train,sub,age,duration))
    rng=np.random.default_rng(seed)
    # Joint observed rows, not a product of independent marginal distributions.
    ds=(np.log1p(s.channel_subscribers)-np.log1p(sub))/.55
    da=(np.log1p(s.age_days)-np.log1p(age))/.55
    dd=(np.log(s.duration_seconds)-np.log(duration))/.55
    n_per_channel=s.groupby('channel_id').video_id.transform('count')
    # Give creators equal influence before closeness weighting. Topic receives soft preference
    # only because near-exact case-study/media support is sparse.
    weights=np.exp(-.5*(ds*ds+da*da+dd*dd))/n_per_channel
    weights*=np.where(s.primary_topic.eq(topic),2.,np.where(s.primary_topic.eq('media'),1.4,1.))
    weights=weights.to_numpy();weights/=weights.sum()
    anchor_ids=rng.choice(len(s),size=draws,p=weights)
    hist=shape(s)
    scale=np.maximum(np.quantile(hist,.75,axis=0)-np.quantile(hist,.25,axis=0),[10.,.75,.7,.5,.7])
    titles,opens,body,tags,hashtags=cfg_values(cfg)
    pool=[]
    # Randomly propose 16 complete feasible packages per draw; don't enumerate combinations.
    # The joint distance to the sampled row controls the conditional choice.
    # Package features are derived from resulting text, never sampled independently.
    width=16
    ti=rng.integers(len(titles),size=(draws,width));oi=rng.integers(len(opens),size=(draws,width));gi=rng.integers(len(tags),size=(draws,width));hi=rng.integers(len(hashtags),size=(draws,width))
    title_len=np.array([len(t) for t in titles]);desc_len=np.array([[len(d+body+'\n\n'+h) for h in hashtags]for d in opens])
    tag_count=np.array([len(t)for t in tags]);hash_count=np.array([h.count('#') for h in hashtags])
    # Chapter markers are a fixed body constraint, not an independently tunable inferred count.
    import re
    chapters=np.array([[len(re.findall(r'(?m)^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}\b',d+body+'\n\n'+h)) for h in hashtags]for d in opens])
    proposals=np.stack([title_len[ti],np.log1p(desc_len[oi,hi]),np.log1p(tag_count[gi]),np.log1p(hash_count[hi]),np.log1p(chapters[oi,hi])],axis=-1)
    d2=np.sum(((proposals-hist[anchor_ids,None,:])/scale)**2,axis=-1)
    p=np.exp(-.5*(d2-d2.min(axis=1,keepdims=True)));p/=p.sum(axis=1,keepdims=True)
    chosen=(np.cumsum(p,axis=1)<rng.random(draws)[:,None]).sum(axis=1).clip(0,width-1)
    keys=[];distance=[]
    for i,j in enumerate(chosen):
        key=(int(ti[i,j]),int(oi[i,j]),int(gi[i,j]),int(hi[i,j]))
        keys.append(key);distance.append(float(np.sqrt(d2[i,j])))
    count=Counter(keys)
    for key,n in count.items():
        i,j,k,l=key;title=titles[i];desc=opens[j]+body+'\n\n'+hashtags[l];tagset=tags[k]
        if len(title)>100 or len(desc)>5000 or len(','.join(tagset))>500:raise ValueError('Infeasible metadata')
        pool.append({'candidate_id':f'P{i:02d}-{j:02d}-{k:02d}-{l:02d}','title':title,'description':desc,'tags':json.dumps(tagset),'hashtags':hashtags[l],
        'title_variant':i,'description_variant':j,'tag_variant':k,'hashtag_variant':l,'draw_count':n,
        'language':'en','primary_topic':topic,'published_at':publish,'channel_subscribers':sub,'age_days':age,'duration_seconds':duration})
    # No raw historical rows or IDs exposed; aggregate only.
    report={'historical_rows':len(s),'historical_channels':s.channel_id.nunique(),'exact_topic_rows':int(s.primary_topic.eq(topic).sum()),'media_topic_rows':int(s.primary_topic.eq('media').sum()),
    'effective_anchor_sample_size':float(1/np.sum(weights**2)),'draws':draws,'unique_feasible_packages':len(pool),'rng_seed':seed,
    'shape_features':['title length','log description length','log tag count','log hashtag count','log chapter markers'],
    'historical_shape_quantiles':{col:[float(v) for v in s[col].quantile([.1,.5,.9])]for col in ('title_length','description_length','tag_count','hashtag_count','chapter_markers')},
    'historical_chapters_at_least_10':int((s.chapter_markers>=10).sum()),'joint_standardized_distance_median':float(np.median(distance)), 'joint_standardized_distance_p90':float(np.quantile(distance,.9)),
    'note':'Kernel matching is heuristic; chapter-rich complete approved descriptions may be outside observed support. Repeated draws are probabilities, not new training observations.'}
    return pd.DataFrame(pool),s,report

def empirical_summary(s):
    def summary(z):
        return {'n':len(z),'channels':z.channel_id.nunique(),'observed_view_quantiles':{str(q):float(z.views.quantile(q)) for q in (.1,.25,.5,.75,.9)}} if len(z) else {'n':0}
    groups={'all_matched':summary(s)}
    # Same context window, observational association only. Not treatment effect.
    for col,bins,labels in [('title_length',[0,50,70,101],['≤50','51–70','71–100']),('tag_count',[-1,0,7,15,1000],['0','1–7','8–15','16+']),('chapter_markers',[-1,0,3,1000],['none','1–3','4+'])]:
        gr=pd.cut(s[col],bins=bins,labels=labels,include_lowest=True)
        groups[col]={str(g):summary(s[gr==g]) for g in labels}
    return groups

def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--small',required=True);p.add_argument('--out-dir',default='reports');p.add_argument('--draws',type=int,default=5000);p.add_argument('--seed',type=int,default=42);p.add_argument('--subscribers',type=int,default=35);p.add_argument('--age-days',type=float,default=30);p.add_argument('--duration-seconds',type=float,default=928.433);p.add_argument('--topic',default='case_study');p.add_argument('--publish-at',default='2027-01-02T12:00:00Z');p.add_argument('--candidate-config');a=p.parse_args()
    if not 1<=a.draws<=10000:raise ValueError('draws 1..10000')
    old,new,novel,merged=prepare_sources(load_source(a.original),load_source(a.small))
    train,_,cut=fresh_split(old,novel,merged)
    cfg=json.loads(Path(a.candidate_config).read_text()) if a.candidate_config else None
    c,s,report=sample_packages(train,a.draws,a.seed,a.subscribers,a.age_days,a.duration_seconds,a.topic,a.publish_at,cfg)
    report['historical_empirical_views']=empirical_summary(s)
    report['scenario']={'subscribers':a.subscribers,'age_days':a.age_days,'duration_seconds':a.duration_seconds,'topic':a.topic,'publish_at_hypothetical':a.publish_at}
    report['training_cutoff']=cut
    # Validate model elsewhere; score only exploratory, without claiming uplift or view prediction.
    train,z=enhance(train),enhance(c);y=np.log1p(train.views.to_numpy());scores={}
    for name in ('ridge_packaging','hgb_metadata','hybrid_text'):
        m=MODELS[name]().fit(train,y);pred=m.predict(z);rel=pred-np.median(pred);scores[name]=rel;c['exploratory_relative_'+name]=rel
    report['relative_score_spans']={k:float(v.max()-v.min()) for k,v in scores.items()}
    report['rank_correlation']={}
    for x,y in itertools.combinations(scores,2):
        v=float(spearmanr(scores[x],scores[y]).statistic);report['rank_correlation'][x+'__'+y]=v if np.isfinite(v) else None
    report['decision']='No optimization recommendation: fresh validation is weak and exact topic support sparse. Keep sampled configurations exploratory; no new training observations or causal/CTR/AVD/view forecasts.'
    c['status']='exploratory_not_validated_for_target_topic'
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);c.to_csv(out/'conditional_metadata_packages.csv',index=False);(out/'conditional_metadata_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
