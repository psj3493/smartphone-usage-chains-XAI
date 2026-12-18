import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')])
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
GN=['functional','sns','content','game','screen']
# per window: group contribution (sum over segments); recency split: share of phi in last 3 h of window
d['len']=d.t1-d.t0; d['recent_frac']=(d.t1.clip(lower=21)-d.t0.clip(lower=21)).clip(lower=0)/d['len']
d['phi_recent']=d.phi*d.recent_frac; d['phi_early']=d.phi-d.phi_recent
W=d.groupby(['id','period','win','group'])[['phi','phi_recent','phi_early']].sum().reset_index()
P=W.groupby(['id','period','group'])[['phi','phi_recent','phi_early']].mean().reset_index()   # person x period x group
P['type']=P.id.map(typ)
print('people per type',typ.value_counts().to_dict())
print('\n[1] Mean contribution to next-hour use (minutes), by type x period')
print(P.pivot_table(index=['group','type'],columns='period',values='phi',aggfunc='mean').round(2).reindex(GN,level=0).to_string())
# [2] baseline differences across types
print('\n[2] Baseline (pre-intervention) contribution: sustained vs fading (Mann-Whitney), 3-group Kruskal')
res=[]
for g in GN:
    for col in ['phi','phi_recent']:
        b=P[(P.period=='base')&(P.group==g)]
        s,f,n=[b[b.type==t][col] for t in ['sustained','fading','nonresponder']]
        res.append(('base',g,col,s.median(),f.median(),n.median(),mannwhitneyu(s,f).pvalue,kruskal(s,f,n).pvalue))
# [3] change wk3-base and wk1-base, sustained vs fading
for per in ['wk1','wk3']:
    for g in GN:
        x=P[P.group==g].pivot_table(index=['id','type'],columns='period',values='phi').reset_index()
        x['chg']=x[per]-x['base']
        s,f,n=[x[x.type==t].chg.dropna() for t in ['sustained','fading','nonresponder']]
        res.append((f'chg_{per}',g,'phi',s.median(),f.median(),n.median(),mannwhitneyu(s,f).pvalue,kruskal(s,f,n).pvalue))
R=pd.DataFrame(res,columns=['test','group','measure','sustained','fading','nonresp','p_sus_vs_fad','p_kruskal'])
R['q_sus_vs_fad']=multipletests(R.p_sus_vs_fad,method='fdr_bh')[1]
print(R.round(3).to_string(index=False))
# [4] mixed model: phi ~ period * type per group (window level, random intercept by person)
print('\n[4] Mixed models (window-level phi ~ period*type, random intercept by person): interaction terms')
W['type']=W.id.map(typ)
for g in GN:
    m=smf.mixedlm('phi ~ C(period, Treatment("base")) * C(type, Treatment("nonresponder"))',W[W.group==g],groups=W[W.group==g].id).fit(reml=False)
    t=m.summary().tables[1]; t=t[t.index.str.contains(':')][['Coef.','P>|z|']]
    print(f'-- {g}'); print(t.to_string())
P.to_csv('person_period_group_phi.csv',index=False)
