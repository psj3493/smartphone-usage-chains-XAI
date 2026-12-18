import numpy as np, pandas as pd, glob, os, warnings; warnings.filterwarnings('ignore')
from scipy.stats import kruskal, mannwhitneyu, fisher_exact, chi2_contingency
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
ids=list(typ.index)
# ---------- demographics by type
q=pd.read_csv('inputs/presurvey.csv',encoding='utf-8-sig',dtype=str); q.columns=['id','sex','age','job','consent','q1','q2','q3','q4','q5','q6','q7','q8','q9','src']
L=pd.read_csv('inputs/overdependence_levels.csv',encoding='utf-8-sig')
D=pd.DataFrame({'id':ids}).merge(q,on='id',how='left').merge(L[['id','sas_total','srhi_total','level']],on='id',how='left')
D['type']=D.id.map(typ); D['age']=D.age.astype(float); D['female']=(D.sex=='여자').astype(int)
D['student']=D.job.isin(['대학생','대학원생']).astype(int); D['worker']=(D.job=='직장인').astype(int)
D['q4o']=D.q4.map({'3시간 이상 5시간 미만':1,'5시간 이상 7시간 미만':2,'7시간 이상 10시간 미만':3,'10시간 이상':4})
D['will_def']=(D.q8=='확실히 있다.').astype(int)
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[(H.in_analysis==1)&(H.valid_day==1)]
b=H[H.day<0].groupby(['id','day']).use_total.sum().groupby('id').mean(); D['base_use_h']=D.id.map(b)/60
T=['sustained','fading','nonresponder']
print('n',D.type.value_counts().to_dict())
for c in ['age','sas_total','srhi_total','base_use_h','q4o']:
    g=[D[D.type==t][c].dropna() for t in T]; print(f'{c:11s}',{t:round(x.median(),1) for t,x in zip(T,g)},'KW p=%.3f'%kruskal(*g).pvalue,'| sus vs fad p=%.3f'%mannwhitneyu(g[0],g[1]).pvalue)
for c in ['female','student','worker','will_def']:
    ct=pd.crosstab(D.type,D[c]).reindex(T); print(f'{c:9s}',{t:f'{int(ct.loc[t,1])}/{int(ct.loc[t].sum())}' for t in T},'chi2 p=%.3f'%chi2_contingency(ct)[1],'| sus vs fad Fisher p=%.3f'%fisher_exact(ct.loc[['sustained','fading']].values)[1])
print(pd.crosstab(D.type,D.job))
D.to_csv('demo_by_type.csv',index=False)
