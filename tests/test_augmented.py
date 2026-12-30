import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from validate_augmented import clean,prepare_sources,fresh_split
from conditional_metadata import sample_packages

def record(i,channel,published='2026-12-01T00:00:00Z',snapshot='2026-12-30T00:00:00Z',views=12):
    t=pd.Timestamp(published);s=pd.Timestamp(snapshot)
    return dict(video_id=str(i),channel_id=channel,published_at=t,snapshot_at=s,age_days=(s-t).total_seconds()/86400,views=views,channel_subscribers=35,duration_seconds=928.433,title='An AI project walkthrough',description='Actual recorded demo',tags='["AI"]',hashtags='#AI',language='en',primary_topic='case_study')

class AugmentedTests(unittest.TestCase):
    def test_duplicate_keeps_latest_snapshot(self):
        a=record(1,'a');b=record(1,'a',snapshot='2026-12-30T01:00:00Z',views=14)
        out=clean(pd.DataFrame([a,b]));self.assertEqual(len(out),1);self.assertEqual(out.views.iloc[0],14)
    def test_inconsistent_identity_rejected(self):
        a=record(1,'a');b=record(1,'b')
        with self.assertRaises(ValueError):clean(pd.DataFrame([a,b]))
    def test_fresh_split_disjoint(self):
        a=pd.DataFrame([record(i,'old'+str(i)) for i in range(10)])
        b=pd.DataFrame([record(100+i,'new'+str(i),published=f'2026-12-{i+1:02d}T00:00:00Z') for i in range(20)])
        old,new,novel,merged=prepare_sources(a,b)
        tr,te,_=fresh_split(old,novel,merged)
        self.assertFalse(set(te.channel_id)&set(old.channel_id))
        self.assertFalse(set(tr.channel_id)&set(te.channel_id))
        self.assertLess(tr.published_at.max(),te.published_at.min())
    def test_conditional_draws_reproducible_and_unlabeled(self):
        df=pd.DataFrame([record(i,'c'+str(i%12)) for i in range(60)])
        a,s,r=sample_packages(df,draws=100,seed=7)
        b,_,_=sample_packages(df,draws=100,seed=7)
        self.assertEqual(a.draw_count.sum(),100);self.assertLessEqual(len(a),100)
        self.assertEqual(a.candidate_id.tolist(),b.candidate_id.tolist())
        self.assertTrue({'video_id','views','likes','comments','channel_id'}.isdisjoint(a.columns))
        self.assertTrue((a.description.str.contains('13:40 Finished Advaita reel')).all())
        self.assertEqual(r['historical_rows'],60)
if __name__=='__main__':unittest.main()
