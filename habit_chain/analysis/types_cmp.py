import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from statsmodels.stats.multitest import multipletests
src=sys.argv[1] if len(sys.argv)>1 else 'tr'
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')]) if src=='tr' else pd.read_csv('gs_bilstm.csv')
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
GN=['functional','sns','content','game','screen']
W=d.groupby(['id','period','win','group']).agg(phi=('phi','sum'),hour=('hour','first')).reset_index()
W['evening']=pd.to_datetime(W.hour).dt.hour>=18
P=W.groupby(['id','period','group']).phi.mean().unstack('group')[GN]       # person x period
Pe=W[W.evening].groupby(['id','period','group']).phi.mean().unstack('group')[GN]
ids=sorted(typ.index); T=typ.loc[ids].values
def perm_test(v,lab,a,b,n=10000,rng=np.random.default_rng(0)):
    v=np.asarray(v); m=~np.isnan(v); v,lab=v[m],lab[m]
    obs=v[lab==a].mean()-v[lab==b].mean(); sel=(lab==a)|(lab==b); vv,ll=v[sel],lab[sel]
    null=np.array([ (lambda p: vv[p==a].mean()-vv[p==b].mean())(rng.permutation(ll)) for _ in range(n)])
    return obs,(np.abs(null)>=abs(obs)).mean()
rows=[]
for scope,PP in [('all hours',P),('evening 18-23',Pe)]:
    base=PP.xs('base',level='period').reindex(ids)
    for g in GN:
        for a_,b_ in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]:
            o,p=perm_test(base[g].values,T,a_,b_); rows.append((scope,'baseline',g,f'{a_} - {b_}',o,p))
        for per in ['wk1','wk2','wk3']:
            ch=(PP.xs(per,level='period')-PP.xs('base',level='period')).reindex(ids)
            for a_,b_ in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]:
                o,p=perm_test(ch[g].values,T,a_,b_); rows.append((scope,f'change {per}',g,f'{a_} - {b_}',o,p))
R=pd.DataFrame(rows,columns=['scope','test','group','contrast','diff_min','p_perm'])
R['q_fdr']=multipletests(R.p_perm,method='fdr_bh')[1]
R.to_csv(f'type_tests_{src}.csv',index=False)
print('tests',len(R),'| p<.05:',(R.p_perm<.05).sum(),'| q<.10:',(R.q_fdr<.10).sum(),'| q<.05:',(R.q_fdr<.05).sum())
print(R[R.p_perm<.05].sort_values('p_perm').round(3).to_string(index=False))
# type-specific baseline profiles
prof=P.xs('base',level='period').reindex(ids).groupby(T).mean().round(2); print('\nbaseline mean contribution by type'); print(prof)
