import pandas as pd, numpy as np
E=pd.read_parquet('events.parquet')
M=pd.read_csv('app_map.csv',encoding='utf-8-sig')
canon=dict(zip(M.raw_name,M.canonical)); grp=dict(zip(M.raw_name,M.group))
E=E.sort_values(['id','ts'],kind='stable').reset_index(drop=True)
E['end']=E.groupby('id').ts.shift(-1)
cap=pd.Timedelta(minutes=30)
E['end']=E[['end']].assign(c=E.ts+cap).min(axis=1)
E.loc[E.end.isna(),'end']=E.ts
# screen session index: increments at every screen ON/OFF event
E['scr']=E.ev.isin(['__ON','__OFF']).groupby(E.id).cumsum()
A=E[~E.ev.str.startswith('__')].copy()
A['app']=A.ev.map(canon); A['group']=A.ev.map(grp)
# merge consecutive records of same canonical app within same screen session -> app sessions
A=A[A.group!='SYS'].copy()   # system screens are intermediate steps, dropped
A['new']=(A.id!=A.id.shift())|(A.app!=A.app.shift())|(A.scr!=A.scr.shift())|((A.ts-A.end.shift()).dt.total_seconds()>60)
A['sid']=A.new.cumsum()
S=A.groupby('sid').agg(id=('id','first'),app=('app','first'),group=('group','first'),start=('ts','first'),end=('end','last'),scr=('scr','first'),iv_start=('iv_start','first'))
# duration = sum of record durations (excludes system-screen gaps)
A['dur']=(A.end-A.ts).dt.total_seconds()
S['dur_s']=A.groupby('sid').dur.sum().values
S=S.reset_index(drop=True)
# transitions: next app session in same screen session, different app, gap <= 5 min
nx=S.groupby('id').shift(-1)
S['next_app']=nx.app; S['next_group']=nx.group; S['gap_s']=(nx.start-S.end).dt.total_seconds()
S['is_trans']=(nx.scr==S.scr)&(nx.app!=S.app)&(S.gap_s<=300)&nx.app.notna()
S.to_parquet('app_sessions.parquet')
T=S[S.is_trans][['id','app','group','next_app','next_group','end','gap_s']].rename(columns={'app':'from_app','group':'from_group','next_app':'to_app','next_group':'to_group','end':'time'})
T.to_parquet('transitions.parquet')
print('app sessions',len(S),'transitions',len(T))
print(S.dur_s.describe().round(1))
print(pd.crosstab(T.from_group,T.to_group))
print('median gap',T.gap_s.median())
# screen sessions
SC=E[E.ev.isin(['__ON','__OFF'])].copy(); SC=SC[SC.ev!=SC.groupby('id').ev.shift()]
SC['nxt']=SC.groupby('id').ts.shift(-1); SC=SC[SC.ev=='__ON'].copy(); SC['len_s']=(SC.nxt-SC.ts).dt.total_seconds()
SC[['id','ts','len_s']].to_parquet('screen_sessions.parquet'); print('screen sessions',len(SC))
