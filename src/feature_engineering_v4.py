"""Train-fold-only lexical, structural, topic and semantic transforms."""
import json,re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import TruncatedSVD,PCA

TOPIC_PATTERNS={
 'rag':r'\brag\b|retrieval.augmented|vector database|vector search',
 'agents':r'agentic|\bagents?\b|multi.agent',
 'mcp':r'\bmcp\b|model context protocol|tool calling|function calling',
 'kg':r'knowledge graph|graphrag|neo4j',
 'evaluation':r'\beval(?:s|uation)?\b|benchmark|guardrail|observability|monitoring|debugging',
 'ops':r'deploy|production|scal(?:e|ing)|docker|kubernetes|azure|aws|gcp',
 'media':r'\bvideo\b|cinematic|\breels?\b|\bimage\b|narration|remotion',
 'orchestration':r'langgraph|langchain|crewai|llamaindex|autogen|workflow',
 'context':r'context engineering|prompt engineering|\bmemory\b|\bcontext window\b',
 'coding':r'\bpython\b|\bcode\b|coding|github|full.stack|javascript|typescript',
 'build':r'\bbuild(?:ing|t)?\b|from scratch|project|walkthrough|tutorial|demo',
 'explain':r'explained|how does|what is|introduction|fundamentals|beginner',
 'opinion':r'why |review|opinion|reaction|thoughts|news',
}
def clean_text(series):return series.fillna('').astype(str).str.replace(r'https?://\S+',' ',regex=True)
def tokens(s):return re.findall(r"\b[\w'-]+\b",s.lower())
def safe_tag_count(s):
    try:
        x=json.loads(s)
        if isinstance(x,list):return len(x)
    except (ValueError,TypeError):pass
    return len([x for x in str(s).split(',') if x.strip()])
def row_style(title,description,tags,hashtags):
    title=str(title);description=str(description);tokens_t=tokens(title);tokens_d=tokens(description)
    ts=set(tokens_t);ds=set(tokens_d)
    chapters=re.findall(r'(?m)^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}\b',description)
    return [len(title),len(tokens_t),len(ts)/max(1,len(tokens_t)),sum(c.isupper() for c in title)/max(1,len(title)),
            sum(c.isdigit() for c in title),title.count('?'),title.count('!'),int('|' in title),int(':' in title),
            int(bool(re.match(r'(?i)^(how|what|why|can|i |building|build)',title))),
            int(bool(re.search(r'(?i)\b(?:free|best|ultimate|complete|new|easy|fast)\b',title))),
            int(bool(re.search(r'(?i)\b(?:202[0-9]|\d+\s*(?:ways|steps|minutes|mins|tips))\b',title))),
            np.log1p(len(description)),np.log1p(len(tokens_d)),len(ds)/max(1,len(tokens_d)),np.log1p(description.count('\n')),
            np.log1p(len(re.findall(r'https?://\S+',description))),np.log1p(len(chapters)),np.log1p(safe_tag_count(tags)),
            np.log1p(len(set(re.findall(r'#[\w]+',hashtags+' '+title+' '+description)))),
            len(ts&ds)/max(1,len(ts)),len(ts&ds)/max(1,len(ts|ds))]
def static_features(df):
    z=df.copy()
    title=z.title.fillna('').astype(str);desc=z.description.fillna('').astype(str);tag=z.tags.fillna('').astype(str);hashes=z.hashtags.fillna('').astype(str)
    t=clean_text(title);d=clean_text(desc);g=clean_text(tag+' '+hashes)
    date=pd.to_datetime(z.published_at,utc=True)
    sa=np.log1p(z.channel_subscribers.to_numpy(float));ag=np.log1p(z.age_days.to_numpy(float));dur=np.log1p(z.duration_seconds.to_numpy(float))
    day=date.dt.dayofweek.to_numpy();hour=date.dt.hour.to_numpy()
    # Only observable context; subscription count is snapshot, not publication-time.
    context=np.column_stack([sa,ag,sa*ag,sa**2,ag**2,dur,sa*dur,ag*dur,np.sin(2*np.pi*day/7),np.cos(2*np.pi*day/7),np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)])
    style=np.array([row_style(a,b,c,e) for a,b,c,e in zip(title,desc,tag,hashes)],float)
    corpus=t+' '+d.str.slice(0,1000)+' '+g
    topic=np.column_stack([corpus.str.contains(p,case=False,regex=True).astype(float).to_numpy() for p in TOPIC_PATTERNS.values()])
    title_topic=np.column_stack([t.str.contains(p,case=False,regex=True).astype(float).to_numpy() for p in TOPIC_PATTERNS.values()])
    # No view/like/comment, channel ID, URL strings, or externally measured current popularity.
    cat=z[['primary_topic','language']].fillna('unknown').astype(str)
    return {'context':context,'style':style,'topic':np.hstack([topic,title_topic]),'cat':cat,'text':[t.tolist(),d.str.slice(0,6000).tolist(),g.tolist()]}
class FoldFeatures:
    def __init__(self,embeddings=None):
        self.embeddings=embeddings
    def fit_transform(self,train,test):
        a,b=static_features(train),static_features(test)
        ohe=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        cae=ohe.fit_transform(a['cat']);cbe=ohe.transform(b['cat'])
        da=np.hstack([a['context'],a['style'],a['topic'],cae])
        db=np.hstack([b['context'],b['style'],b['topic'],cbe])
        scal=StandardScaler();das=scal.fit_transform(da);dbs=scal.transform(db)
        va=[];vb=[]
        for k,kind,n,ngram in [(0,'word',1600,(1,2)),(0,'char_wb',1800,(3,5)),(1,'word',2200,(1,2)),(1,'char_wb',1400,(3,4)),(2,'word',900,(1,2))]:
            v=TfidfVectorizer(analyzer=kind,ngram_range=ngram,min_df=3,max_features=n,sublinear_tf=True,norm='l2',strip_accents='unicode')
            va.append(v.fit_transform(a['text'][k]));vb.append(v.transform(b['text'][k]))
        xa=sparse.hstack(va,format='csr');xb=sparse.hstack(vb,format='csr')
        # Train-only text vocabulary for shared cosine similarity.
        shared=TfidfVectorizer(min_df=3,max_features=3000,ngram_range=(1,2),sublinear_tf=True).fit(sum(a['text'],[]))
        def similarities(z):
            t,d,g=(shared.transform(x) for x in z['text'])
            return np.column_stack([np.asarray(t.multiply(d).sum(1)).ravel(),np.asarray(t.multiply(g).sum(1)).ravel(),np.asarray(d.multiply(g).sum(1)).ravel()])
        sima,simb=similarities(a),similarities(b)
        svd=TruncatedSVD(n_components=48,random_state=42,n_iter=5);lsa=svd.fit_transform(xa);lsb=svd.transform(xb)
        densea=np.hstack([da,sima,lsa]);denseb=np.hstack([db,simb,lsb])
        ridgea=sparse.hstack([xa,sparse.csr_matrix(das),sparse.csr_matrix(sima)],format='csr')
        ridgeb=sparse.hstack([xb,sparse.csr_matrix(dbs),sparse.csr_matrix(simb)],format='csr')
        out={'style':(da,db),'lexical_dense':(densea,denseb),'lexical_sparse':(ridgea,ridgeb)}
        if self.embeddings is not None:
            ia=np.array([self.embeddings['index'][str(x)] for x in train.video_id]);ib=np.array([self.embeddings['index'][str(x)] for x in test.video_id])
            ma=[self.embeddings[n][ia] for n in ('title','description','tags')]
            mb=[self.embeddings[n][ib] for n in ('title','description','tags')]
            def cos(m):return np.column_stack([(m[0]*m[1]).sum(1),(m[0]*m[2]).sum(1),(m[1]*m[2]).sum(1)])
            pa=[];pb=[]
            for e,f in zip(ma,mb):
                pca=PCA(n_components=24,svd_solver='randomized',random_state=42)
                pa.append(pca.fit_transform(e));pb.append(pca.transform(f))
            sema=np.hstack([cos(ma),*pa]);semb=np.hstack([cos(mb),*pb])
            scaler=StandardScaler();sa=scaler.fit_transform(sema);sb=scaler.transform(semb)
            out['transformer_dense']=(np.hstack([densea,sema]),np.hstack([denseb,semb]))
            out['transformer_sparse']=(sparse.hstack([ridgea,sparse.csr_matrix(sa)],format='csr'),sparse.hstack([ridgeb,sparse.csr_matrix(sb)],format='csr'))
        return out
