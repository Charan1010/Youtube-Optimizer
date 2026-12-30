#!/usr/bin/env python3
"""Expand a benchmark through the upload playlists of observed small creators.
Official public Data API only; no subscriber-count search filter, no view-based selection.
Output is exclusively videos on channels whose current subscriber count is below max-subs.
"""
import argparse, collections, csv, datetime as dt, json, os, random, re
from pathlib import Path
from collect_youtube_metadata import api, chunks, parse_date, timestamp, seconds, number, channel_bucket, RELEVANT

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--seed',default='youtube_benchmark/candidate_metadata.csv')
 p.add_argument('--out-dir',default='youtube_small_channels')
 p.add_argument('--max-subs',type=int,default=100)
 p.add_argument('--target',type=int,default=1000)
 p.add_argument('--max-per-channel',type=int,default=12)
 p.add_argument('--min-seconds',type=int,default=240)
 p.add_argument('--upload-pages',type=int,default=2)
 p.add_argument('--discovery-searches',type=int,default=24,help='Additional searches to discover distinct smaller creators (0..24)')
 p.add_argument('--discovery-batch',choices=('initial','second'),default='initial',help='Use distinct discovery query batches instead of repeating identical searches')
 a=p.parse_args()
 if not (1<=a.max_subs<=10000 and 1<=a.target<=10000 and 1<=a.max_per_channel<=50 and 1<=a.upload_pages<=3 and 0<=a.discovery_searches<=24):p.error('invalid limits')
 key=os.environ.get('YOUTUBE_API_KEY')
 if not key:raise SystemExit('Set YOUTUBE_API_KEY privately in your environment.')
 with open(a.seed,encoding='utf-8',newline='') as f:seed=list(csv.DictReader(f))
 seed_by_channel=collections.defaultdict(list)
 for r in seed:
  if r['channel_subscribers'] and int(r['channel_subscribers'])<a.max_subs:
   seed_by_channel[r['channel_id']].append(r)
 now=dt.datetime.now(dt.timezone.utc);cutoff=now-dt.timedelta(days=540)
 original_seed_channels=len(seed_by_channel)
 # New long-tail queries improve distinct-channel coverage; filter by size after channels.list.
 queries=[('agent_build','AI agent personal project walkthrough'),('agent_arch','agentic AI from scratch demo'),('agent_ops','deploy AI agent small project'),('rag','RAG pipeline side project'),('agentic_rag','agentic RAG project demo'),('mcp','MCP server personal project'),('kg','knowledge graph AI project walkthrough'),('orchestration','multi agent system personal project'),('tools','LLM function calling demo'),('evaluation','AI agent evaluation project'),('context','context engineering hands on project'),('media','AI video pipeline personal project')]
 bands=[(now-dt.timedelta(days=180),now),(cutoff,now-dt.timedelta(days=180))]
 if a.discovery_batch=='second':
  queries=[('agent_build','AI agent weekend project programming walkthrough'),('mcp','MCP server self hosted development demo'),('kg','graph RAG knowledge graph build tutorial'),('orchestration','LangGraph multi agent architecture project'),('rag','local RAG developer project walkthrough'),('case_study','LLM developer engineering case study demo'),('agent_arch','AI agent workflow architecture implementation'),('agent_ops','AI workflow automation deployment project'),('fullstack','AI app live coding engineering project'),('media','open source AI video generation workflow demo'),('evaluation','agent evaluation testing practical project'),('context','context engineering developer project tutorial')]
  # Alternate age bands; distinct queries and new creators rather than another identical search.
  searches=[(topic,q,*bands[i%len(bands)]) for i,(topic,q) in enumerate(queries)][:a.discovery_searches]
 else:searches=[(topic,query,lo,hi) for topic,query in queries for lo,hi in bands][:a.discovery_searches]
 for idx,(topic,q,lo,hi) in enumerate(searches,1):
  d=api('search',{'part':'snippet','type':'video','q':q,'publishedAfter':timestamp(lo),'publishedBefore':timestamp(hi),'order':'date','maxResults':50,'relevanceLanguage':'en','fields':'items(id/videoId,snippet/channelId)'},key)
  for item in d.get('items',[]):
   vid=item.get('id',{}).get('videoId');cid=item.get('snippet',{}).get('channelId')
   if vid and cid:seed_by_channel[cid].append({'video_id':vid,'channel_id':cid,'all_topics':topic})
  print('Discovery search',idx,'/',len(searches),flush=True)
 if not seed_by_channel:raise SystemExit('No candidate creators in seed or discovery searches')
 channels={}
 for ids in chunks(sorted(seed_by_channel)):
  data=api('channels',{'part':'statistics,contentDetails','id':','.join(ids),'fields':'items(id,statistics(subscriberCount,hiddenSubscriberCount),contentDetails(relatedPlaylists/uploads))'},key)
  for ch in data.get('items',[]):
   stats=ch.get('statistics',{});n=number(stats.get('subscriberCount'))
   if stats.get('hiddenSubscriberCount') or n is None or n>=a.max_subs:continue
   playlist=ch.get('contentDetails',{}).get('relatedPlaylists',{}).get('uploads')
   if playlist:channels[ch['id']]=(n,playlist)
 candidates={r['video_id']:r['channel_id'] for c in channels for r in seed_by_channel[c]}
 print('Eligible seed channels:',len(channels),'seed videos:',len(candidates),flush=True)
 for idx,(cid,(_,playlist)) in enumerate(channels.items(),1):
  token=None
  for page in range(a.upload_pages):
   params={'part':'contentDetails','playlistId':playlist,'maxResults':50,'fields':'nextPageToken,items(contentDetails(videoId,videoPublishedAt))'}
   if token:params['pageToken']=token
   data=api('playlistItems',params,key)
   for item in data.get('items',[]):
    d=item.get('contentDetails',{})
    if d.get('videoId') and d.get('videoPublishedAt') and parse_date(d['videoPublishedAt'])>=cutoff:
     candidates[d['videoId']]=cid
   token=data.get('nextPageToken')
   if not token:break
  if idx%10==0 or idx==len(channels):print('Expanded',idx,'/',len(channels),'channels;',len(candidates),'unique videos',flush=True)
 fields='items(id,snippet(title,description,tags,thumbnails,channelId,channelTitle,publishedAt,liveBroadcastContent,defaultLanguage,defaultAudioLanguage),contentDetails(duration),statistics(viewCount,likeCount,commentCount),status(privacyStatus))'
 rows=[]
 for ids in chunks(sorted(candidates)):
  data=api('videos',{'part':'snippet,contentDetails,statistics,status','id':','.join(ids),'fields':fields},key)
  for v in data.get('items',[]):
   s=v['snippet'];cid=s['channelId'];st=v.get('statistics',{});duration=seconds(v.get('contentDetails',{}).get('duration'))
   if cid not in channels or not duration or duration<a.min_seconds or number(st.get('viewCount')) is None:continue
   if v.get('status',{}).get('privacyStatus')!='public' or s.get('liveBroadcastContent') in ('live','upcoming'):continue
   if not RELEVANT.search(s['title']) or not cutoff<=parse_date(s['publishedAt'])<=now:continue
   subs=channels[cid][0];seed_topics=sorted({t for r in seed_by_channel[cid] for t in r.get('all_topics','').split('|') if t})
   age=(now-parse_date(s['publishedAt'])).total_seconds()/86400
   rows.append(dict(video_id=v['id'],title=s['title'],description=s.get('description',''),tags=json.dumps(s.get('tags',[]),ensure_ascii=False),hashtags='|'.join(dict.fromkeys(re.findall(r'(?<!\w)#[\w]+',s['title']+' '+s.get('description','')))),thumbnail_url=next((s['thumbnails'][k]['url'] for k in ('maxres','standard','high','medium','default') if k in s.get('thumbnails',{})),''),channel_id=cid,channel_title=s['channelTitle'],published_at=s['publishedAt'],duration_seconds=duration,views=number(st['viewCount']),likes=number(st.get('likeCount')),comments=number(st.get('commentCount')),channel_subscribers=subs,creator_size=channel_bucket(subs),age_days=round(age,3),age_band='recent' if age<180 else 'prior',primary_topic=seed_topics[0] if seed_topics else 'unknown',all_topics='|'.join(seed_topics),query_strata='small_channel_uploads',language=s.get('defaultLanguage') or s.get('defaultAudioLanguage'),source='YouTube Data API v3',snapshot_at=timestamp(now),url='https://www.youtube.com/watch?v='+v['id']))
 if not rows:raise SystemExit('No eligible videos after filtering.')
 # Round-robin by creator to avoid any one channel dominating the balanced set.
 rng=random.Random(42);groups=collections.defaultdict(list)
 for r in rows:groups[r['channel_id']].append(r)
 for group in groups.values():rng.shuffle(group)
 ids=sorted(groups);rng.shuffle(ids);chosen=[]
 for round_index in range(a.max_per_channel):
  for cid in ids:
   if len(chosen)>=a.target:break
   if round_index<len(groups[cid]):chosen.append(groups[cid][round_index])
  if len(chosen)>=a.target:break
 out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
 for name,data in [('small_channel_candidates.csv',rows),('small_channel_balanced.csv',chosen)]:
  with (out/name).open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(data)
 original_ids={s['video_id'] for s in seed}
 report={'snapshot_at':timestamp(now),'seed_small_channels':original_seed_channels,'discovery_batch':a.discovery_batch,'discovery_search_calls':len(searches),'candidate_channels_before_size_filter':len(seed_by_channel),'verified_small_channels':len(channels),'candidate_ids':len(candidates),'eligible':len(rows),'achieved':len(chosen),'distinct_channels':len({r['channel_id'] for r in chosen}),'max_subscribers_exclusive':a.max_subs,'max_per_channel':a.max_per_channel,'original_seed_overlap':sum(r['video_id'] in original_ids for r in rows),'note':'Expansion by seed creator; not a representative random census. Review relevance of expanded uploads; topic labels are inherited from seed channels. Use channel-disjoint validation; deduplicate against original sample. Subscriber count is current, possibly rounded.'}
 (out/'quality_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
