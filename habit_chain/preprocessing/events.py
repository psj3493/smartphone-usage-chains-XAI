# Extract slim event table (ts, screen/app) from all raw logs -> parquet
import pandas as pd, numpy as np, glob, os
out=[]
for f in sorted(glob.glob('logs/*.csv')):
    pid=os.path.basename(f)[:4]
    d=pd.read_csv(f,usecols=['timestamp_ms','screen_state','top_app','intervention_yn'],encoding='utf-8-sig',dtype=str)
    d['ts']=pd.to_datetime(pd.to_numeric(d.timestamp_ms),unit='ms',utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    iv=d.loc[d.intervention_yn.notna(),'ts'].min().normalize()
    e=d[d.top_app.notna()|d.screen_state.notna()].copy()
    e['ev']=np.where(e.top_app.notna(),e.top_app.str.strip(),np.where(e.screen_state.str.endswith('OFF'),'__OFF','__ON'))
    e=e[['ts','ev']].sort_values('ts',kind='stable'); e['id']=pid; e['iv_start']=iv
    out.append(e)
E=pd.concat(out,ignore_index=True); E.to_parquet('events.parquet')
print(len(E)); print(E.groupby('id').ts.agg(['min','max']).head(3))
