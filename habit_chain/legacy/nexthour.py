import sys; 
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from data import FEATS
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig')
H=H[H.in_analysis==1].sort_values(['id','hour']).reset_index(drop=True)
L=3  # previous 3 hours as input
lag=[H.groupby('id')[FEATS].shift(k).add_suffix(f'_l{k}') for k in range(1,L+1)]
X=pd.concat([*lag,H[['hour_sin','hour_cos','weekend','intervention']]],axis=1)
ok=H.observed.eq(1)&H.groupby('id')['observed'].shift(1).eq(1)&X.notna().all(axis=1)
X,y,g=X[ok].values,H.use_total[ok].values,H.id[ok].values
print('samples',len(y))
pr=np.zeros(len(y)); base=np.zeros(len(y))
for tr,te in GroupKFold(5).split(X,y,g):
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=0).fit(X[tr],y[tr]); pr[te]=m.predict(X[te])
r2=lambda p:1-((p-y)**2).sum()/((y-y.mean())**2).sum()
prev=H.use_total.groupby(H.id).shift(1)[ok].values
print(f'next-hour use (person split): model R2 {r2(pr):+.3f} | naive "same as previous hour" R2 {r2(prev):+.3f}')
