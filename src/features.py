"""Observable features only. No outcomes, channel identities or URLs in predictors."""
import re
import pandas as pd
import numpy as np

def prepare(df):
    df=df.copy()
    for col in ('title','description','hashtags','tags','language','primary_topic'):
        df[col]=df[col].fillna('').astype(str)
    dates=pd.to_datetime(df['published_at'],utc=True)
    df['log_subscribers']=np.log1p(pd.to_numeric(df.channel_subscribers))
    df['log_age']=np.log1p(pd.to_numeric(df.age_days).clip(lower=0))
    df['duration_seconds']=pd.to_numeric(df.duration_seconds)
    df['weekday']=dates.dt.dayofweek.astype(str)
    df['publish_hour_utc']=dates.dt.hour.astype(str)
    df['title_length']=df.title.str.len()
    df['description_length']=df.description.str.len()
    df['hashtag_count']=df.hashtags.str.count('#')
    df['tag_count']=df.tags.str.count('"')//2
    df['chapter_markers']=df.description.str.count(r'(?m)^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}\b')
    # Text links are not useful semantic features and may expose channel-specific identities.
    df['title_text']=df.title
    df['description_text']=df.description.str.replace(r'https?://\S+',' ',regex=True)
    df['tag_text']=df.tags+' '+df.hashtags
    return df

