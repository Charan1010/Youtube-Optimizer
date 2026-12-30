#!/usr/bin/env python3
"""Official YouTube Data API v3: public AI engineering long-form benchmark.

Use a personally authorized API key in YOUTUBE_API_KEY; never commit it.
No media requests, no views/likes filtering, no inference, and no private analytics.
"""
import argparse, collections, csv, datetime as dt, json, os, random, re, urllib.error, urllib.parse, urllib.request
from pathlib import Path
URL='https://www.googleapis.com/youtube/v3/'
TOPICS=(
 ('agent_build','build AI agent tutorial'),
 ('agent_arch','agentic AI architecture engineering'),
 ('agent_ops','production AI agents deployment'),
 ('rag','build RAG pipeline tutorial'),
 ('agentic_rag','agentic RAG implementation'),
 ('mcp','model context protocol MCP server tutorial'),
 ('kg','knowledge graph RAG engineering'),
 ('orchestration','LangGraph multi agent workflow'),
 ('tools','LLM tool calling function calling'),
 ('evaluation','LLM evaluation AI agent guardrails'),
 ('observability','LLM observability agent debugging'),
 ('context','context engineering AI agents'),
 ('fullstack','AI full stack application project'),
 ('multimodal','multimodal AI agent project'),
 ('media','AI video generation pipeline project'),
 ('case_study','AI engineering project walkthrough'),
)
# Broad title-level relevance check. Human audit of all retained rows recommended.
RELEVANT=re.compile(r'\b(?:AI|LLM[s]?|agentic|agents?|RAG|MCP|LangGraph|LangChain|CrewAI|knowledge graph|retrieval.augmented|large language model[s]?|context engineering|tool calling|vector database|generative AI)\b',re.I)
def timestamp(d): return d.astimezone(dt.timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')
def parse_date(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00'))
def seconds(s):
 m=re.fullmatch(r'P(?:(\d+)D)?T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?',s or '')
 if not m:return None
 d,h,mi,sec=map(lambda x:int(x or 0),m.groups());return d*86400+h*3600+mi*60+sec
def number(value):
 return int(value) if value not in (None,'') else None
def channel_bucket(n):
 if n is None:return 'hidden_or_missing'
 if n<1000:return 'under_1k'
 if n<10000:return '1k_10k'
 if n<100000:return '10k_100k'
 if n<1000000:return '100k_1m'
 return '1m_plus'
def api(path,params,key):
 url=URL+path+'?'+urllib.parse.urlencode(dict(params,key=key))
 try:
  with urllib.request.urlopen(url,timeout=30) as req:return json.load(req)
 except urllib.error.HTTPError as e:
  # Do not show URL, key, raw headers or response (may contain identifying details).
  raise RuntimeError(f'YouTube API {path} returned HTTP {e.code}; check your project quota/key permissions') from None
 except (urllib.error.URLError,TimeoutError):
  raise RuntimeError(f'YouTube API {path} connection failed') from None
def chunks(x,size=50):
 return (x[i:i+size] for i in range(0,len(x),size))
def balanced_sample(rows,limit):
 # Round-robin topic x age band x creator size, with no outcome-based selection.
 # Dedup before balancing; cap per channel softly, then use leftovers if necessary.
 rng=random.Random(42);groups=collections.defaultdict(list)
 for r in rows:groups[(r['primary_topic'],r['age_band'],r['creator_size'])].append(r)
 for a in groups.values():rng.shuffle(a)
 keys=sorted(groups);rng.shuffle(keys)
 chosen=[];counts=collections.Counter();deferred=[]
 while keys and len(chosen)<limit:
  remaining=[]
  for k in keys:
   a=groups[k]
   if not a:continue
   r=a.pop()
   if counts[r['channel_id']]>=20:deferred.append(r)
   else:chosen.append(r);counts[r['channel_id']]+=1
   if a:remaining.append(k)
   if len(chosen)>=limit:break
  keys=remaining
 if len(chosen)<limit:chosen+=deferred[:limit-len(chosen)]
 return chosen
def main():
 p=argparse.ArgumentParser();p.add_argument('--out-dir',default='youtube_benchmark');p.add_argument('--target',type=int,default=1000);p.add_argument('--min-seconds',type=int,default=240);p.add_argument('--as-of',help='UTC ISO date (defaults to now)');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if not 1<=a.target<=1000 or a.min_seconds<240:p.error('target 1..1000, min-seconds >= 240')
 now=parse_date(a.as_of) if a.as_of else dt.datetime.now(dt.timezone.utc)
 if now.tzinfo is None:now=now.replace(tzinfo=dt.timezone.utc)
 if now>dt.datetime.now(dt.timezone.utc):p.error('as-of cannot be in the future')
 bands={'recent':(now-dt.timedelta(days=180),now),'prior':(now-dt.timedelta(days=540),now-dt.timedelta(days=180))}
 # No sorting by viewCount. Date ordering samples recent posts; relevance captures matching topics.
 strata=[(name,q,band,lo,hi,order) for name,q in TOPICS for band,(lo,hi) in bands.items() for order in ('date','relevance')]
 print(f'{len(strata)} search.list calls, max 50 results each; up to {len(strata)*50} raw candidate IDs before dedup/filter. Video/channel calls batched in groups of 50.')
 if a.dry_run:return
 key=os.environ.get('YOUTUBE_API_KEY')
 if not key:raise SystemExit('Set YOUTUBE_API_KEY securely in your own environment; never paste it into a chat.')
 meta=collections.defaultdict(set); search_counts=[]
 for name,q,band,lo,hi,order in strata:
  d=api('search',{'part':'snippet','type':'video','q':q,'publishedAfter':timestamp(lo),'publishedBefore':timestamp(hi),'order':order,'relevanceLanguage':'en','maxResults':50,'fields':'items(id/videoId)'},key)
  ids=[i['id']['videoId'] for i in d.get('items',[]) if i.get('id',{}).get('videoId')]
  search_counts.append({'topic':name,'age_band':band,'order':order,'count':len(ids)})
  for id in ids:meta[id].add((name,band,order))
  print(name,band,order,len(ids),'unique',len(meta))
 videos=[]
 for ids in chunks(sorted(meta)):
  d=api('videos',{'part':'snippet,contentDetails,statistics,status','id':','.join(ids),'fields':'items(id,snippet(title,description,tags,thumbnails,channelId,channelTitle,publishedAt,liveBroadcastContent,defaultLanguage,defaultAudioLanguage),contentDetails(duration),statistics(viewCount,likeCount,commentCount),status(privacyStatus))'},key)
  videos+=d.get('items',[])
 channels={}
 for ids in chunks(sorted({v['snippet']['channelId'] for v in videos})):
  d=api('channels',{'part':'statistics','id':','.join(ids),'fields':'items(id,statistics(subscriberCount,hiddenSubscriberCount))'},key)
  channels.update({x['id']:x.get('statistics',{}) for x in d.get('items',[])})
 snapshot=timestamp(dt.datetime.now(dt.timezone.utc));rows=[]; excluded=collections.Counter()
 for v in videos:
  i=v['id'];s=v['snippet'];stats=v.get('statistics',{});n=seconds(v.get('contentDetails',{}).get('duration'))
  if v.get('status',{}).get('privacyStatus')!='public':excluded['not_public']+=1;continue
  if s.get('liveBroadcastContent') in ('live','upcoming'):excluded['live_or_upcoming']+=1;continue
  if n is None or n<a.min_seconds:excluded['too_short_or_missing']+=1;continue
  if not RELEVANT.search(s['title']):excluded['title_relevance']+=1;continue
  channel=channels.get(s['channelId'],{});sub=None if channel.get('hiddenSubscriberCount') else number(channel.get('subscriberCount'))
  if number(stats.get('viewCount')) is None:excluded['view_count_missing']+=1;continue
  matches=sorted(meta[i]);topics=sorted({x[0] for x in matches}); published=parse_date(s['publishedAt'])
  if not bands['prior'][0]<=published<=now:excluded['outside_window']+=1;continue
  age_band='recent' if published>=bands['recent'][0] else 'prior'
  rows.append(dict(video_id=i,title=s['title'],description=s.get('description',''),tags=json.dumps(s.get('tags',[]),ensure_ascii=False),hashtags='|'.join(dict.fromkeys(re.findall(r'(?<!\w)#[\w]+',s['title']+' '+s.get('description','')))),thumbnail_url=next((s['thumbnails'][k]['url'] for k in ('maxres','standard','high','medium','default') if k in s.get('thumbnails',{})),''),channel_id=s['channelId'],channel_title=s['channelTitle'],published_at=s['publishedAt'],duration_seconds=n,views=number(stats['viewCount']),likes=number(stats.get('likeCount')),comments=number(stats.get('commentCount')),channel_subscribers=sub,creator_size=channel_bucket(sub),age_days=round((parse_date(snapshot)-published).total_seconds()/86400,3),age_band=age_band,primary_topic=topics[0],all_topics='|'.join(topics),query_strata='|'.join(':'.join(x) for x in matches),language=s.get('defaultLanguage') or s.get('defaultAudioLanguage'),source='YouTube Data API v3',snapshot_at=snapshot,url='https://www.youtube.com/watch?v='+i))
 out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);chosen=balanced_sample(rows,min(a.target,len(rows)))
 fields=list(rows[0]) if rows else ['video_id','title','description','tags','hashtags','thumbnail_url','channel_id','channel_title','published_at','duration_seconds','views','likes','comments','channel_subscribers','creator_size','age_days','age_band','primary_topic','all_topics','query_strata','language','source','snapshot_at','url']
 for fname,data in [('candidate_metadata.csv',rows),('balanced_benchmark.csv',chosen)]:
  with (out/fname).open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
 report={'snapshot_at':snapshot,'search_window_end':timestamp(now),'min_seconds':a.min_seconds,'quota_search_calls':len(strata),'search_counts':search_counts,'unique_candidate_ids':len(meta),'video_details_returned':len(videos),'eligible':len(rows),'achieved':len(chosen),'excluded':dict(excluded),'distinct_channels':len({r['channel_id'] for r in chosen}),'creator_size_counts':dict(collections.Counter(r['creator_size'] for r in chosen)),'notes':['Search discovery is not a random census. English relevance is a preference, not a language guarantee; title matching requires human screening.','Subscriber count at collection is not subscriber count at publication and can be rounded or hidden.','No competitor impressions, CTR, AVD, traffic sources, or private analytics.','Views, likes, and comments are contemporaneous outcomes: do not use likes or comments as pre-publication predictor features.','Report achieved count; never fill missing rows synthetically. Review API policies and refresh/delete stored API metadata as required.']}
 (out/'quality_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
