import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import mannwhitneyu, kruskal, wilcoxon
rng=np.random.default_rng(1)
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
HF=pd.read_csv('inputs/hourly_features.csv',usecols=['id','day','valid_day','use_total'])
HF=HF[HF.valid_day==1&HF.id.isin(typ.index)] if False else HF[(HF.valid_day==1)&(HF.id.isin(typ.index))]
D=HF.groupby(['id','day']).use_total.sum().reset_index()
base=D[D.day<0].groupby('id').use_total.mean(); e=D[D.day.between(0,6)].groupby('id').use_total.mean(); l=D[D.day.between(14,20)].groupby('id').use_total.mean()
Re=1-e/base; Rl=1-l/base
def classify(c=0.10,r=0.5):
    t=pd.Series('fading',index=Re.index); t[Re<c]='nonresponder'; t[(Re>=c)&(Rl>=r*Re)]='sustained'; return t
print('agreement main vs recomputed', (classify().reindex(typ.index)==typ).mean())
H=pd.read_parquet('gs_hourly_attr.parquet'); IMM=['sns','content','game']
P=H[H.group.isin(IMM)&(H.lag>=-4)].groupby(['id','period','win']).phi.sum().groupby(['id','period']).mean().unstack('period'); d=(P.wk3-P.base)
rows=[]
for c in [0.05,0.10,0.15]:
    for r in [0.4,0.5,0.6]:
        t=classify(c,r).reindex(d.index); n=t.value_counts().to_dict()
        ps=mannwhitneyu(d[t=='sustained'],d[t=='nonresponder']).pvalue; pf=mannwhitneyu(d[t=='sustained'],d[t=='fading']).pvalue
        rows.append((c,r,n.get('sustained',0),n.get('fading',0),n.get('nonresponder',0),d[t=='sustained'].median(),d[t=='fading'].median(),d[t=='nonresponder'].median(),ps,pf))
R=pd.DataFrame(rows,columns=['early_cut','keep_ratio','n_sus','n_fad','n_non','d_sus','d_fad','d_non','p_sus_non','p_sus_fad']); print(R.round(3).to_string(index=False)); R.to_csv('thr_type_sens.csv',index=False)
# dependence boundary bootstrap CI
L=pd.read_csv('paperviz_long_tr.csv'); L=L[L.span=='recent 4 h']
def boundary(s,win=0.1):
    s=s.sort_values('val'); s=s[s.val>0]
    if len(s)<50: return np.nan
    m=s.phi.rolling(max(int(len(s)*win),20),center=True,min_periods=10).mean()
    pos=s.val[(m>0).values]; return pos.iloc[0] if len(pos) else np.nan
ids=L.id.unique(); out=[]
for g in ['sns','content','functional']:
    S=L[L.group==g]; est=boundary(S)
    bs=[]
    for b in range(500):
        samp=rng.choice(ids,len(ids),replace=True); bs.append(boundary(pd.concat([S[S.id==i] for i in samp])))
    bs=np.array(bs); out.append((g,est,np.nanpercentile(bs,2.5),np.nanpercentile(bs,97.5)))
print(pd.DataFrame(out,columns=['factor','boundary_min','ci_lo','ci_hi']).round(1))
# overdependence tertiles for beta
od=pd.read_csv('inputs/overdependence_levels.csv',encoding='utf-8-sig').set_index('id')
I=pd.read_csv('paperviz_long_tr.csv'); I=I[(I.period=='base')&(I.row=='Functional use, recent 4 h')]
sl=I.groupby('id').apply(lambda x: np.polyfit(np.log1p(x.val),x.phi,1)[0] if x.val.gt(0).sum()>=3 else np.nan).dropna()
tt=od.loc[sl.index,'level_tertile']
print('tertile medians',[round(sl[tt==k].median(),2) for k in [1,2,3]],'KW p=%.3f'%kruskal(*[sl[tt==k] for k in [1,2,3]]).pvalue, 'n',[int((tt==k).sum()) for k in [1,2,3]])
