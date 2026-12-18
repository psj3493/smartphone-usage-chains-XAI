import pandas as pd, numpy as np
from scipy.stats import spearmanr
s=pd.read_csv('survey_raw.csv',encoding='utf-8-sig',dtype=str)
m={'전혀 그렇지 않다.':1,'그렇지 않다.':2,'약간 그렇지 않다.':3,'약간 그렇다.':4,'그렇다.':5,'매우 그렇다.':6}
ids=s.iloc[:,0]; A=s.iloc[:,10:43].apply(lambda c:c.str.strip().map(m)); H=s.iloc[:,43:55].apply(lambda c:c.str.strip().map(m))
print('cols',A.shape,H.shape,'missing',A.isna().sum().sum(),H.isna().sum().sum())
def alpha(X):
    k=X.shape[1]; return k/(k-1)*(1-X.var().sum()/X.sum(1).var())
d=pd.DataFrame({'id':ids,'SAS33':A.sum(1),'SRHI12':H.sum(1)})
print('alpha SAS33 %.3f  SRHI %.3f'%(alpha(A),alpha(H)))
# item-total corr
it=[np.corrcoef(A.iloc[:,i],A.drop(columns=A.columns[i]).sum(1))[0,1] for i in range(33)]
print('lowest item-total:',sorted([(round(v,2),i+1) for i,v in enumerate(it)])[:5])
b=pd.read_csv('merged_basic.csv')
d=d.merge(b[['id','base_min_day','iv_min_day','base_sessions_day','q4o','sex','age']],on='id',how='left')
L=d[d.base_min_day.notna()].copy(); print('n with logs',len(L))
print(L[['SAS33','SRHI12']].describe().round(1).T)
print('hist SAS33:',np.histogram(L.SAS33,bins=[33,66,99,132,165,199])[0])
for x in ['base_min_day','base_sessions_day','q4o','age','SRHI12']:
    r=spearmanr(L.SAS33,L[x]); print('SAS33 vs',x,round(r.statistic,3),'p=%.3f'%r.pvalue)
for x in ['base_min_day','base_sessions_day']:
    r=spearmanr(L.SRHI12,L[x]); print('SRHI vs',x,round(r.statistic,3),'p=%.3f'%r.pvalue)
print('SAS by sex', L.groupby('sex').SAS33.mean().round(1).to_dict())
q=L.SAS33.quantile([1/3,2/3]).values; print('tertile cuts',q)
L['lvl']=pd.cut(L.SAS33,[-1,q[0],q[1],999],labels=[1,2,3]); print(L.lvl.value_counts().sort_index().to_dict())
print('mean item cut (>=4 avg i.e. >=132):',(L.SAS33>=132).sum(), ' >=3.5 avg(>=116):',(L.SAS33>=116).sum())
L[['id','SAS33','SRHI12','lvl']].to_csv('scores.csv',index=False)
