import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from score_candidate_metadata import candidates
from validate_model import enhance,context_model,text_model
from train_baseline import split

class ValidationTests(unittest.TestCase):
    def test_candidate_grid(self):
        c=candidates()
        self.assertEqual(len(c),3024)
        self.assertEqual(len(c.drop_duplicates(['title','description','tags'])),3024)
        self.assertEqual(c.title.nunique(),28)
        self.assertTrue((c.title.str.len()<=100).all())
        self.assertTrue((c.description.str.len()<=5000).all())
        self.assertTrue(c.description.str.contains('13:40 Finished Advaita reel').all())
        self.assertTrue(c.description.str.contains('https://github.com/HimanshuMohanty-Git24/visvarupa',regex=False).all())
        self.assertTrue(c.description.str.contains('https://tao-studio.thankfulsky-13529b85.centralindia.azurecontainerapps.io/',regex=False).all())
        self.assertEqual(c.channel_subscribers.nunique(),1)
        self.assertEqual(c.age_days.nunique(),1)
        self.assertTrue({'views','likes','comments'}.isdisjoint(c.columns))
        z=enhance(c)
        self.assertTrue(np.isfinite(z.log_duration).all())
    def test_custom_candidate_config(self):
        c=candidates(config={'titles':['An AI project'],'openings':['A clear summary'],'fixed_body':'\n\nCode link','tag_sets':[['AI']],'hashtags':['#AI']})
        self.assertEqual(len(c),1)
        self.assertEqual(c.title.iloc[0],'An AI project')
        self.assertIn('Code link',c.description.iloc[0])
        self.assertNotIn('Viśvarūpa',c.description.iloc[0])
    def test_no_outcome_or_identity_features(self):
        forbidden={'views','likes','comments','channel_id','channel_title','video_id','url','thumbnail_url'}
        for m in (context_model(False),context_model(True),text_model()):
            columns=[]
            for _,_,x in m.steps[0][1].transformers:
                columns.extend([x] if isinstance(x,str) else x)
            self.assertTrue(forbidden.isdisjoint(columns))
    def test_chronological_group_split(self):
        df=pd.DataFrame({'published_at':pd.date_range('2026-01-01',periods=12,tz='UTC'),
                         'channel_id':['a','b','c','d','e','f','g','h','i','a','j','k']})
        train,test,_=split(df)
        self.assertTrue(set(train.channel_id).isdisjoint(test.channel_id))
        self.assertLess(train.published_at.max(),test.published_at.min())
if __name__=='__main__':
    unittest.main()
