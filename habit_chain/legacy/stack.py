import sys; 
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from scipy.stats import spearmanr
from data import FEATS
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig')
H=H[(H.in_analysis==1)&(H.day<0)&(H.observed==1)].copy()
H['female']=(H.sex=='여자').astype(int)
X=H[FEATS+['hour_sin','hour_cos','weekend','age','female']].values; y=H.sas_total.values; g=H.id.values
print('rows',len(H),'people',H.id.nunique())
def ev(split,name):
    pr=np.zeros(len(y))
    for tr,te in split:
        m=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(X[tr],y[tr]); pr[te]=m.predict(X[te])
    row_r2=1-((pr-y)**2).sum()/((y-y.mean())**2).sum()
    P=pd.DataFrame({'id':g,'p':pr,'y':y}).groupby('id').mean()
    per_r2=1-((P.p-P.y)**2).sum()/((P.y-P.y.mean())**2).sum()
    print(f'{name:38s} row-level R2 {row_r2:+.3f} | person-level R2 {per_r2:+.3f}, rho {spearmanr(P.p,P.y).statistic:+.3f}')
ev(KFold(5,shuffle=True,random_state=0).split(X),'random row split (same person in train&test)')
ev(GroupKFold(5).split(X,y,g),'person split (new people only)')
