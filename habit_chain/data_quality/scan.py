import pandas as pd, glob, sys, os
cols=['device_id','timestamp','timestamp_ms','screen_state','top_app','unlock','notif_count','intervention_yn']
rows=[]; apps={}; ss=set(); iv=set()
for f in sorted(glob.glob(os.path.join(sys.argv[1],'*.csv'))):
    d=pd.read_csv(f,usecols=cols,encoding='utf-8-sig',low_memory=False)
    d['ts']=pd.to_datetime(d.timestamp)
    a=d[d.top_app.notna()]
    for k,v in a.top_app.value_counts().items(): apps[k]=apps.get(k,0)+v
    ss.update(d.screen_state.dropna().unique()); iv.update(map(str,d.intervention_yn.dropna().unique()))
    ivd=d[d.intervention_yn.notna()]
    ivstart=ivd.loc[ivd.intervention_yn.astype(str).isin(['Y','1','True','1.0']),'ts'].min() if len(ivd) else None
    rows.append(dict(f=os.path.basename(f)[:4],start=d.ts.min().date(),end=d.ts.max().date(),days=d.ts.dt.date.nunique(),
      app_events=len(a),n_apps=a.top_app.nunique(),unlock=d.unlock.notna().sum(),iv_nonnull=len(ivd),iv_start=ivstart,
      ms_dt_med=a.ts.diff().dt.total_seconds().median()))
r=pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
print(r.to_string()); print(r.describe(include='all').T.to_string())
print('screen_state:',ss); print('intervention vals:',iv)
s=pd.Series(apps).sort_values(ascending=False); print(len(s)); print(s.head(60).to_string())
s.to_csv('app_counts.csv')
