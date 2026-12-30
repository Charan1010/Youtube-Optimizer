"""V4 feature/ablation and inner temporal+channel model selection.
Outer holdout is V3's already observed cohort, not independent confirmation.
"""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from feature_engineering_v4 import FoldFeatures
from validate_augmented import load_source,prepare_sources,fresh_split,original_reused_split,metrics,info

SPECS=[
 ('style_hgb15','style','hgb',15,10,False),
 ('style_hgb31','style','hgb',31,15,False),
 ('style_hgb15_weighted','style','hgb',15,10,True),
 ('lexical_hgb15','lexical_dense','hgb',15,10,False),
 ('lexical_hgb31_weighted','lexical_dense','hgb',31,15,True),
 ('lexical_ridge10','lexical_sparse','ridge',10,0,False),
 ('lexical_ridge50_weighted','lexical_sparse','ridge',50,0,True),
 ('transformer_hgb15','transformer_dense','hgb',15,10,False),
 ('transformer_hgb31_weighted','transformer_dense','hgb',31,15,True),
 ('transformer_ridge10','transformer_sparse','ridge',10,0,False),
 ('transformer_ridge50_weighted','transformer_sparse','ridge',50,0,True),
]
def inner_folds(train):
    """Two ordered periods, channel-disjoint validation, from outer training only."""
    dates=train.published_at
    a,b=dates.quantile([.60,.80])
    folds=[]
    for lo,hi in [(a,b),(b,dates.max()+pd.Timedelta(seconds=1))]:
        te=train[(dates>=lo)&(dates<hi)]
        tr=train[(dates<lo)&~train.channel_id.isin(te.channel_id)]
        assert set(tr.channel_id).isdisjoint(te.channel_id)
        assert tr.published_at.max()<te.published_at.min()
        if len(tr)<200 or te.channel_subscribers.between(20,70).sum()<25:
            raise ValueError('Insufficient inner fold target cohort')
        folds.append((tr,te,str(lo)))
    return folds

def fit_predict(spec,features,train):
    name,block,kind,size,l2,weighted=spec
    x,z=features[block]
    y=np.log1p(train.views.to_numpy(float))
    w=None
    if weighted:
        sub=train.channel_subscribers.to_numpy()
        w=np.where((sub>=20)&(sub<=70),3.,np.where(sub<100,1.5,1.))
    if kind=='ridge':m=Ridge(alpha=size,solver='lsqr')
    else:m=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=size,min_samples_leaf=22,l2_regularization=l2,random_state=42)
    m.fit(x,y,sample_weight=w);return np.maximum(0,m.predict(z))

def select(specs,fold_results):
    """Choose each feature block and final model by pooled target-cohort inner MAE."""
    names=[s[0] for s in specs]
    y=np.concatenate([f['target'] for f in fold_results])
    preds={n:np.concatenate([f['pred'][n] for f in fold_results]) for n in names}
    errors={n:float(mean_absolute_error(y,p)) for n,p in preds.items()}
    best={}
    for block in sorted({s[1] for s in specs}):
        best[block]=min((s[0] for s in specs if s[1]==block),key=lambda n:errors[n])
    # Compare strongest linear and nonlinear representatives. Blend weights only by inner validation.
    linear=min((s[0] for s in specs if s[2]=='ridge'),key=lambda n:errors[n])
    nonlinear=min((s[0] for s in specs if s[2]=='hgb'),key=lambda n:errors[n])
    weights=(0,.25,.5,.75,1.)
    alpha=min(weights,key=lambda w:mean_absolute_error(y,w*preds[linear]+(1-w)*preds[nonlinear]))
    ens_error=float(mean_absolute_error(y,alpha*preds[linear]+(1-alpha)*preds[nonlinear]))
    single=min(errors,key=errors.get)
    selected='inner_selected_blend' if ens_error<errors[single]-1e-9 else single
    return {'inner_target_mae':errors,'block_winner':best,'best_single':single,'ensemble':{'linear':linear,'nonlinear':nonlinear,'linear_weight':alpha,'mae':ens_error},'selected':selected,'inner_target_total':len(y)}

def fit_blocks(train,test,emb,specs):
    feats=FoldFeatures(emb).fit_transform(train,test)
    return {s[0]:fit_predict(s,feats,train) for s in specs}

def final_eval(train,test,emb,specs,sel):
    pred=fit_blocks(train,test,emb,specs);y=np.log1p(test.views.to_numpy(float))
    out={n:metrics(y,p,test) for n,p in pred.items()}
    e=sel['ensemble'];p=e['linear_weight']*pred[e['linear']]+(1-e['linear_weight'])*pred[e['nonlinear']]
    out['inner_selected_blend']=metrics(y,p,test)
    return out

def load_embeddings(path,merged):
    if path is None:return None
    with np.load(path,allow_pickle=False) as z:
        ids=z['video_id']
        if len(ids)!=len(set(ids)) or set(ids)!=set(merged.video_id.astype(str)):raise ValueError('Embedding cache identity mismatch')
        e={'index':{str(v):i for i,v in enumerate(ids)}}
        for n in ('title','description','tags'):
            v=z[n];assert v.shape==(len(ids),384) and np.isfinite(v).all();e[n]=v
    return e

def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--small',required=True);p.add_argument('--embeddings');p.add_argument('--out',default='reports/validation_v4.json');p.add_argument('--confirm-data-rights',action='store_true',help='Confirm documented authorization for this specific data and analytical use; not a substitute for provider approval.');a=p.parse_args()
    if not a.confirm_data_rights:p.error('Confirm the dataset and analytics use are authorized before processing.')
    old,new,novel,merged=prepare_sources(load_source(a.original),load_source(a.small))
    tr,te,cut=fresh_split(old,novel,merged);emb=load_embeddings(a.embeddings,merged)
    specs=[s for s in SPECS if emb is not None or not s[1].startswith('transformer')]
    folds=inner_folds(tr)
    fold_results=[];fold_info=[]
    for i,(ftr,fte,fc) in enumerate(folds,1):
        m=fte.channel_subscribers.between(20,70).to_numpy()
        y=np.log1p(fte.views.to_numpy(float));pred=fit_blocks(ftr,fte,emb,specs)
        fold_results.append({'pred':{k:v[m] for k,v in pred.items()},'target':y[m]})
        f=info(ftr,fte,fc);f['target_mae']={k:float(mean_absolute_error(y[m],v[m])) for k,v in pred.items()};fold_info.append(f)
        print('inner fold',i,f,flush=True)
    sel=select(specs,fold_results);print('Frozen selection',sel,flush=True)
    # Outer holdout has been examined in V3. This is a reuse, not new blind test.
    outer=final_eval(tr,te,emb,specs,sel)
    # Old broad V1/2 holdout retained for descriptive comparison only; selection locked above.
    otr,ote,oc=original_reused_split(old,merged)
    broad=final_eval(otr,ote,emb,specs,sel)
    report={'data_rows':len(merged),'feature_blocks':['context nonlinear interactions','lexical/style and structure','topic regex reclassification','word and character TF-IDF','train-only LSA','title-description-tags shared TF-IDF cosine']+(['official pretrained MiniLM 384d title/description/tag embeddings, cosine and train-only PCA'] if emb is not None else []),
    'encoder':{'used':emb is not None,'source':'sentence-transformers/all-MiniLM-L6-v2 official quantized ONNX' if emb is not None else None,'truncation_tokens':{'title':96,'description':128,'tags':96} if emb is not None else None},
    'excluded_features':['views/likes/comments as input','channel IDs/titles','URLs as text','thumbnail pixels unavailable','unavailable historical prepublication topic popularity','unobserved CTR/AVD/hook/pacing','external current search counts'],
    'inner_split_info':fold_info,'selection_frozen_before_reused_holdout':sel,
    'reused_v3_external_temporal_holdout':{'split':info(tr,te,cut),'models':outer},
    'reused_original_broad_holdout':{'split':info(otr,ote,oc),'models':broad},
    'limitations':['Outer tests seen in earlier versions; no independent confirmation.','Inner selection pools 20–70-subscriber MAE of two earlier channel-disjoint chronological periods.','Frozen pretrained encoder may operate on entire input without supervised fitting; all learned TF-IDF/LSA/PCA/scales are fit within train folds only.','Observational metadata prediction does not identify effect of changing title or thumbnail; no TPE or causal claim.']}
    Path(a.out).write_text(json.dumps(report,indent=2))
    print('Saved',a.out,flush=True)
    n=sel['selected'];print('Heldout reused selected',n,outer[n]['subscribers_20_70'],outer[n]['under_100'],flush=True)
if __name__=='__main__':main()
