"""Counterfactual metadata configurations, not fabricated observations.
The result is exploratory because new/small-channel validation is weak.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from validate_model import enhance,MODELS

TITLES=[
 "I Built an AI Agent That Turns Philosophy Into Cinematic Reels",
 "From a Philosophical Question to a Cinematic Reel | Tao Sūtradhāra",
 "How I Built a Knowledge Graph AI Pipeline for Cinematic Reels",
 "Building AI Agents That Research, Write and Render a Video",
 "An AI Agentic Pipeline: From Philosophy to a Finished Reel",
 "Knowledge Graph RAG to Video: My End-to-End AI Project",
 "What Happens When AI Agents Explore Indian Philosophy?",
 "How AI Agents Turn Scripture Research Into a Cinematic Reel",
 "The Engineering Behind My AI-Powered Philosophy Video Studio",
 "I Built a Multi-Stage AI Pipeline for Source-Grounded Video",
 "AI Engineering Project Walkthrough: Knowledge Graph to Video",
 "Can AI Turn a Philosophical Question Into a Short Film?",
 "From MCP Research Tools to a Cinematic Reel | My AI Project",
 "Building a Source-Grounded AI Video Studio with Azure and MCP",
 "How I Connect LLM Agents, a Knowledge Graph and Video Rendering",
 "Inside Tao Sūtradhāra: A Knowledge-Graph-Based Agentic AI Pipeline",
 "A Real AI Agent Workflow: Planner, Researcher, Writer, Video",
 "How My AI Studio Researches the Bhagavad Gita and Builds a Reel",
 "My Agentic AI Project: Verified Sources, Storyboards and Reels",
 "I Built a Philosophy-to-Video Pipeline Using AI Agents",
 "A Practical Agentic AI Demo: From Research Plan to Final Reel",
 "How I Use MCP and Knowledge Graphs to Generate Grounded Videos",
 "Seed to Reel: An End-to-End Agentic AI Engineering Walkthrough",
 "Building a Cinematic Reel with AI Agents and Verified Evidence",
 "Indian Sacred Texts to Cinematic Reels | A Knowledge Graph-Powered Agentic AI Pipeline",
 "Indian Sacred Texts to AI-Generated Reels | An Agentic Engineering Walkthrough",
 "Building an Agentic AI Pipeline for Indian Sacred Texts and Cinematic Reels",
 "From Indian Sacred Texts to Cinematic Reels | Knowledge Graph + AI Agents",
]
OPENINGS=[
 "I built Tao Sūtradhāra to turn a philosophical question into a source-grounded cinematic reel. This walkthrough shows the finished result and the engineering behind it.",
 "What happens when a philosophical thought becomes an input to a knowledge-graph-based agentic AI system? Follow the question from research objectives to the finished reel.",
 "This is an end-to-end AI engineering project rather than a standalone chatbot. Watch how a planner, researcher, scriptwriter, storyboarder and media pipeline work together.",
 "Explore how the Viśvarūpa scripture knowledge graph supports a real source-grounded video generation workflow, with AI agents and deterministic verification.",
 "From an idea to evidence, narration and a finished film: I walk through the architecture, show the evolving knowledge graph, and reveal the output.",
 "In this project walkthrough, I explain tool calling, evidence validation, bounded retries, measured audio and rendering through Tao Sūtradhāra.",
]
END="""\n\nThe workflow: research planning → MCP entity discovery and graph expansion → verified passages → script → human approval → storyboard → speech → selected images → Remotion video. The implementation uses Azure-hosted services and Python orchestration.\n\nViśvarūpa knowledge graph credit: Himanshu Mohanty: https://github.com/HimanshuMohanty-Git24/visvarupa
\nTry the read-only Tao demo (pre-generated examples): https://tao-studio.thankfulsky-13529b85.centralindia.azurecontainerapps.io/
\nCode and architecture: https://github.com/Charan1010/tao
\nLinkedIn: https://www.linkedin.com/in/charan-simha-reddy-g-b3aa6b127/
\nDisclosure: The walkthrough is my real screen recording and spoken commentary. The finished reel uses AI-generated narration and visuals.
\n00:00 Tao intro
\n01:04 Origin story
\n03:53 Seed
\n04:20 Planner
\n04:49 Researcher
\n06:38 Scriptwriter
\n07:46 Storyboard
\n09:29 Narration
\n10:32 Images
\n12:54 Assembly
\n13:40 Finished Advaita reel
\n15:23 Closing links"""
TAG_SETS=[
 ["agentic AI","AI agents","AI engineering","knowledge graph","MCP","AI project","video generation"],
 ["knowledge graph RAG","RAG pipeline","retrieval augmented generation","MCP server","LLM tool calling","AI engineering"],
 ["AI video generation","cinematic reels","storyboard","AI narration","Remotion","agentic workflow"],
 ["AI project walkthrough","AI application","Python","Azure","AI agents","system design"],
 ["Indian philosophy","Bhagavad Gita","Upanishads","AI agents","knowledge graph","Tao Sutradhara"],
 ["source grounded AI","AI agent architecture","guardrails","LLM","MCP","knowledge graph","video pipeline"],
]
HASHTAGS=["#AgenticAI #AIEngineering #KnowledgeGraph","#AIAgents #MCP #RAG","#AIVideoGeneration #AIProject #Philosophy"]

def candidates(subscribers=35,age=30,topic='case_study',duration=928.433,publish='2027-01-02T12:00:00Z',config=None):
    cfg=config or {}
    titles=cfg.get('titles',TITLES); openings=cfg.get('openings',OPENINGS)
    tag_sets=cfg.get('tag_sets',TAG_SETS); hashtags=cfg.get('hashtags',HASHTAGS)
    fixed_body=cfg.get('fixed_body',END)
    for name,vals in [('titles',titles),('openings',openings),('hashtags',hashtags)]:
        if not isinstance(vals,list) or not vals or not all(isinstance(x,str) for x in vals):
            raise ValueError(f'{name} must be a nonempty list of strings')
    if not isinstance(fixed_body,str) or not isinstance(tag_sets,list) or not tag_sets or not all(isinstance(x,list) and all(isinstance(t,str) for t in x) for x in tag_sets):
        raise ValueError('fixed_body must be a string and tag_sets a list of string lists')
    if len(titles)*len(openings)*len(tag_sets)*len(hashtags)>10000:
        raise ValueError('Candidate grid exceeds 10,000 combinations')
    rows=[]
    for i,(t,d,tags,h) in enumerate(itertools.product(titles,openings,tag_sets,hashtags)):
        desc=d+fixed_body+'\n\n'+h
        rows.append({'candidate_id':f'C{i+1:04d}','title':t,'description':desc,'tags':json.dumps(tags),'hashtags':h,
                     'title_variant':titles.index(t),'description_variant':openings.index(d),'tag_variant':tag_sets.index(tags),'hashtag_variant':hashtags.index(h),
                     'language':'en','primary_topic':topic,'published_at':publish,'channel_subscribers':subscribers,'age_days':age,'duration_seconds':duration})
    assert len(rows)==len({(r['title'],r['description'],r['tags']) for r in rows})
    assert all(len(r['title'])<=100 and len(r['description'])<=5000 for r in rows)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out-dir',default='reports');p.add_argument('--subscribers',type=int,default=35);p.add_argument('--age-days',type=int,default=30);p.add_argument('--duration-seconds',type=float,default=928.433);p.add_argument('--topic',default='case_study');p.add_argument('--candidate-config',help='Optional JSON containing titles, openings, fixed_body, tag_sets and hashtags');p.add_argument('--publish-at',default='2027-01-02T12:00:00Z', help='Hypothetical fixed example only, not a publication schedule.');a=p.parse_args()
    df=enhance(pd.read_csv(a.data).drop_duplicates('video_id'))
    cfg=json.loads(Path(a.candidate_config).read_text()) if a.candidate_config else None
    c=candidates(a.subscribers,a.age_days,a.topic,a.duration_seconds,a.publish_at,cfg);z=enhance(c)
    y=np.log1p(df.views.to_numpy());scores={}
    for name in ('ridge_packaging','hgb_metadata','hybrid_text'):
        m=MODELS[name]().fit(df,y);p=m.predict(z);scores[name]=np.maximum(0,p)
        c['exploratory_'+name+'_log1p_score']=scores[name]
    # Center within fixed-context scenario to display within-model relative scores only.
    # Not a view forecast or reliable causal ranking for a 35-subscriber creator.
    rel=np.array([x-np.median(x) for x in scores.values()])
    c['median_relative_log_score']=np.median(rel,axis=0)
    c['min_relative_log_score']=rel.min(axis=0)
    c['max_relative_log_score']=rel.max(axis=0)
    c['ranking_status']='exploratory_only_not_validated_for_small_channels'
    # No single optimum selected; show disagreements among models and title groups.
    corr={}
    for n1,n2 in itertools.combinations(scores,2):corr[n1+'__'+n2]=float(spearmanr(scores[n1],scores[n2]).statistic)
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    c.to_csv(out/'candidate_metadata_exploratory.csv',index=False)
    c.groupby('title')['median_relative_log_score'].agg(['median','min','max']).to_csv(out/'candidate_title_sensitivity.csv')
    report={'configurations':len(c),'unique_titles':int(c.title_variant.nunique()),'description_variants':int(c.description_variant.nunique()),'tag_sets':int(c.tag_variant.nunique()),'hashtag_sets':int(c.hashtag_variant.nunique()),
            'scenario_note':'Fixed hypothetical comparison only; not a scheduled upload. Duration is actual selected cut.','scenario':{'subscribers':a.subscribers,'age_days':a.age_days,'duration_seconds':a.duration_seconds,'topic':a.topic,'publish_at_hypothetical_example':a.publish_at},
            'rank_correlation_between_models':corr,'relative_score_range':{n:[float(v.min()-np.median(v)),float(v.max()-np.median(v))] for n,v in scores.items()},
            'decision':'No TPE or causal uplift optimization recommended: small-channel predictive validation inadequate. Candidate scores are associations from observational metadata. Use editorial relevance, A/B test after real publication, and own retention metrics. No prediction of views, CTR or AVD made.'}
    (out/'candidate_sensitivity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
