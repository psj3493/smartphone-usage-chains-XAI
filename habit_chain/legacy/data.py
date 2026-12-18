import numpy as np, pandas as pd
GR=['MSG','SNS','CONTENT','GAME','INFO','LIFE']
FEATS=[f'use_{g}' for g in GR]+['app_sessions','screen_sessions','short_checks']+[f'tr_{a}_{b}' for a in GR for b in GR]
def load(period='base'):
    H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig')
    H=H[H.in_analysis==1]
    H=H[(H.day<0) if period=='base' else (H.day>=0)&(H.day<=13)]  # 14 days each
    ids=sorted(H.id.unique())
    P=H.groupby('id').first().loc[ids]
    y=P.sas_total.values.astype(float); age=P.age.values.astype(float); sex=(P.sex=='여자').astype(float).values
    V=H[FEATS].values.astype(float); V=np.log1p(V)
    obs=H.observed.values==1
    V[~obs]=np.nan
    Hh=H.assign(**{f:V[:,k] for k,f in enumerate(FEATS)})
    # full sequence (336 x D)
    seq=np.stack([Hh[Hh.id==i].sort_values('hour')[FEATS].values for i in ids])
    # 24-hour profile: mean over days of each hour (observed hours only)
    prof=np.stack([Hh[Hh.id==i].groupby('hour_of_day')[FEATS].mean().reindex(range(24)).values for i in ids])
    return ids,seq,prof,y,np.c_[age,sex],P
