import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
from train_baseline import split
from features import prepare
class BaselineTests(unittest.TestCase):
    def test_group_holdout(self):
        df=pd.DataFrame({'channel_id':['a','b','c','d','a'],'published_at':pd.date_range('2025-01-01',periods=5).astype(str)})
        tr,te,_=split(df)
        self.assertFalse(set(tr.channel_id)&set(te.channel_id))
        self.assertNotIn('a',tr.channel_id.tolist())
    def test_date_range(self):
        df=pd.DataFrame({'channel_id':list('abcde'),'published_at':pd.date_range('2025-01-01',periods=5).astype(str)})
        tr,te,_=split(df)
        self.assertLess(tr.published_at.max(),te.published_at.min())

