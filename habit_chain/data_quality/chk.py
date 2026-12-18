import pandas as pd,sys
f=sys.argv[1]
d=pd.read_csv(f,usecols=['timestamp','screen_state','top_app','intervention_yn','notif_count'],encoding='utf-8-sig')
d['ts']=pd.to_datetime(d.timestamp)
a=d[d.top_app.notna()].copy()
a['same']=a.top_app.eq(a.top_app.shift())
print('top_app rows',len(a),'consecutive duplicates',a.same.mean().round(3))
print(a.ts.diff().dt.total_seconds().describe().round(1).to_string())
e=d[d.top_app.notna()|d.screen_state.notna()][['timestamp','screen_state','top_app']]
print(e.iloc[200:240].to_string())
iv=d[d.intervention_yn.notna()]
print(iv.timestamp.head(15).to_string()); print(iv.ts.dt.hour.value_counts().sort_index().to_string())
print('iv per day',iv.groupby(iv.ts.dt.date).size().describe().to_string())
