import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from feature_engineering_v4 import static_features,safe_tag_count,row_style
from validate_v4 import inner_folds,select,SPECS
class V4Tests(unittest.TestCase):
    def test_outcomes_ids_not_predictors(self):
        df=pd.DataFrame([dict(title='How I built an AI agent?',description='See https://example.com/private\n00:00 intro',tags='["MCP","RAG"]',hashtags='#AI',channel_id='one',channel_title='private',video_id='aaa',views=1,likes=0,comments=0,channel_subscribers=35,age_days=30,duration_seconds=928.,published_at='2026-12-01T12:00:00Z',primary_topic='agent_build',language='en')])
        a=static_features(df)
        changed=df.assign(views=999,likes=99,comments=50,channel_id='other',channel_title='other',video_id='bbb')
        b=static_features(changed)
        for n in ('context','style','topic'):np.testing.assert_array_equal(a[n],b[n])
        self.assertEqual(a['text'],b['text'])
        self.assertNotIn('example.com',a['text'][1][0])
        self.assertEqual(safe_tag_count('["a","b"]'),2)
        self.assertEqual(a['style'].shape[1],22)
    def test_inner_forward_disjoint(self):
        n=1200
        df=pd.DataFrame({'published_at':pd.date_range('2026-01-01',periods=n,tz='UTC'),'channel_id':[f'C{i}' for i in range(n)],'channel_subscribers':35})
        for tr,te,_ in inner_folds(df):
            self.assertLess(tr.published_at.max(),te.published_at.min())
            self.assertFalse(set(tr.channel_id)&set(te.channel_id))
    def test_selection_uses_inner_predictions_only(self):
        specs=[('linear','lexical_sparse','ridge',10,0,False),('tree','style','hgb',15,10,False)]
        folds=[{'target':np.array([1.,2.]),'pred':{'linear':np.array([1.,2.]),'tree':np.array([3.,4.])}}]
        s=select(specs,folds)
        self.assertEqual(s['selected'],'linear')
        self.assertEqual(s['inner_target_total'],2)
if __name__=='__main__':unittest.main()
