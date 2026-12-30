import datetime,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import collect_small_channels as m

class SmallCollectionTest(unittest.TestCase):
 def test_small_seed_and_discovered_channels_only(self):
  ts=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(days=1)).isoformat()
  def api(path,p,key):
   if path=='search':
    return {'items':[{'id':{'videoId':'newsmall'},'snippet':{'channelId':'small2'}},{'id':{'videoId':'newlarge'},'snippet':{'channelId':'large'}}]}
   if path=='channels':
    return {'items':[{'id':c,'statistics':{'subscriberCount':str(500 if c=='large' else 35)},'contentDetails':{'relatedPlaylists':{'uploads':c}}} for c in p['id'].split(',')]}
   if path=='playlistItems':
    self.assertNotEqual(p['playlistId'],'large')
    return {'items':[{'contentDetails':{'videoId':'extra_'+p['playlistId'],'videoPublishedAt':ts}}]}
   if path=='videos':
    self.assertNotIn('newlarge',p['id'])
    return {'items':[{'id':i,'snippet':{'title':'AI project tutorial','channelId':'small1' if i in ('seed','extra_small1') else 'small2','channelTitle':'Creator','publishedAt':ts,'description':'source #AI','tags':['AI'],'thumbnails':{'default':{'url':'https://example.invalid/foo.jpg'}}},'contentDetails':{'duration':'PT10M'},'statistics':{'viewCount':'11'},'status':{'privacyStatus':'public'}} for i in p['id'].split(',')]}
   raise AssertionError(path)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'seed.csv'
   p.write_text('video_id,channel_id,channel_subscribers,all_topics\nseed,small1,40,agent_build\nlarge1,large,500,agent_build\n')
   with patch.object(m,'api',api),patch.object(sys,'argv',['x','--seed',str(p),'--out-dir',d,'--discovery-searches','1','--discovery-batch','second']),patch.dict(os.environ,{'YOUTUBE_API_KEY':'mock-key'}):
    m.main()
   report=json.loads((Path(d)/'quality_report.json').read_text())
   with (Path(d)/'small_channel_balanced.csv').open() as f:rows=list(csv.DictReader(f))
   self.assertEqual(report['verified_small_channels'],2)
   self.assertEqual(len(rows),4)
   self.assertTrue(all(int(r['channel_subscribers'])<100 for r in rows))
   self.assertEqual({'small1','small2'},{r['channel_id'] for r in rows})

