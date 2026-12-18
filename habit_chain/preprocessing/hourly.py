import pandas as pd, numpy as np, glob, os
GR=['MSG','SNS','CONTENT','GAME','INFO','LIFE']
S=pd.read_parquet('app_sessions.parquet'); T=pd.read_parquet('transitions.parquet'); SC=pd.read_parquet('screen_sessions.parquet')
# observed hours (any raw row) per participant
obs=[]
for f in sorted(glob.glob('logs/*.csv')):
    pid=os.path.basename(f)[:4]
    t=pd.to_datetime(pd.to_numeric(pd.read_csv(f,usecols=['timestamp_ms'],dtype=str).timestamp_ms),unit='ms',utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    obs.append(pd.DataFrame({'id':pid,'hour':t.dt.floor('h').unique()}))
OBS=pd.concat(obs); OBS['observed']=1
info=S.groupby('id').iv_start.first()
first=pd.read_parquet('events.parquet',columns=['id','ts']).groupby('id').ts.min().dt.normalize()
# grid: 35 days x 24 h from first day
rows=[]
for pid in first.index:
    hrs=pd.date_range(first[pid],periods=35*24,freq='h'); rows.append(pd.DataFrame({'id':pid,'hour':hrs}))
Gd=pd.concat(rows,ignore_index=True)
# usage minutes by group: split app sessions at hour boundaries (sessions <= ~2h after merge; split generally)
S2=S[['id','group','start','dur_s']].copy(); S2['end']=S2.start+pd.to_timedelta(S2.dur_s,unit='s')
parts=[]
cur=S2.copy()
for _ in range(6):
    h=cur.start.dt.floor('h'); nb=h+pd.Timedelta(hours=1)
    seg_end=cur.end.where(cur.end<=nb,nb)
    parts.append(pd.DataFrame({'id':cur.id,'group':cur.group,'hour':h,'sec':(seg_end-cur.start).dt.total_seconds()}))
    cur=cur[cur.end>nb].copy(); cur['start']=nb[cur.index]
    if cur.empty: break
U=pd.concat(parts).groupby(['id','hour','group']).sec.sum().unstack(fill_value=0)/60
U=U.reindex(columns=GR,fill_value=0); U.columns=[f'use_{g}' for g in GR]; U=U.reset_index()
# app session starts
N=S.assign(hour=S.start.dt.floor('h')).groupby(['id','hour']).size().rename('app_sessions').reset_index()
# transitions by pair
T['hour']=T.time.dt.floor('h'); T['pair']='tr_'+T.from_group+'_'+T.to_group
TR=T.groupby(['id','hour','pair']).size().unstack(fill_value=0)
cols=[f'tr_{a}_{b}' for a in GR for b in GR]; TR=TR.reindex(columns=cols,fill_value=0).reset_index()
# screen sessions
SC['hour']=SC.ts.dt.floor('h')
SS=SC.groupby(['id','hour']).agg(screen_sessions=('len_s','size'),short_checks=('len_s',lambda x:(x<10).sum()),screen_sec_median=('len_s','median')).reset_index()
H=Gd.merge(OBS,on=['id','hour'],how='left').merge(U,on=['id','hour'],how='left').merge(N,on=['id','hour'],how='left').merge(TR,on=['id','hour'],how='left').merge(SS,on=['id','hour'],how='left')
fill=[c for c in H.columns if c.startswith(('use_','tr_'))]+['app_sessions','screen_sessions','short_checks','observed']
H[fill]=H[fill].fillna(0)
for c in ['observed','app_sessions','screen_sessions','short_checks']+[c for c in H.columns if c.startswith('tr_')]: H[c]=H[c].astype(int)
H['use_total']=H[[f'use_{g}' for g in GR]].sum(axis=1)
H['tr_total']=H[cols].sum(axis=1)
H['day']=((H.hour.dt.normalize()-H.id.map(info)).dt.days).astype(int)   # 0 = intervention start
H['intervention']=(H.day>=0).astype(int)
H['hour_of_day']=H.hour.dt.hour
H['hour_sin']=np.sin(2*np.pi*H.hour_of_day/24).round(4); H['hour_cos']=np.cos(2*np.pi*H.hour_of_day/24).round(4)
H['weekend']=(H.hour.dt.dayofweek>=5).astype(int)
# day validity as in manuscript: >=90% of 24 hours observed
dv=H.groupby(['id','day'])['observed'].mean().ge(0.9).astype(int).rename('valid_day').reset_index()
H=H.merge(dv,on=['id','day'])
P=pd.read_csv('id_map.csv',encoding='utf-8-sig')[['id','device_id','sex','age']]
L=pd.read_csv('overdependence_levels.csv',encoding='utf-8-sig')[['id','sas_total','level','level_tertile','srhi_total','careless_flag','in_analysis']]
H=H.merge(P,on='id',how='left').merge(L,on='id',how='left')
H['in_analysis']=H.in_analysis.fillna(0).astype(int)
for c in [c for c in H.columns if c.startswith('use_')]+['screen_sec_median']: H[c]=H[c].round(3)
front=['id','device_id','hour','day','intervention','hour_of_day','hour_sin','hour_cos','weekend','observed','valid_day']
meta=['sex','age','sas_total','level','level_tertile','srhi_total','careless_flag','in_analysis']
mid=['use_total']+[f'use_{g}' for g in GR]+['app_sessions','screen_sessions','short_checks','screen_sec_median','tr_total']+cols
H=H[front+mid+meta].sort_values(['id','hour'])
H.to_csv('hourly_features.csv',index=False,encoding='utf-8-sig')
print(H.shape, H.id.nunique(), H.groupby('id').size().unique())
print(H[['use_total','tr_total','screen_sessions','observed','valid_day']].describe().round(2))
print('valid days per id (median)',H.groupby('id')['valid_day'].mean().mul(35).median())
