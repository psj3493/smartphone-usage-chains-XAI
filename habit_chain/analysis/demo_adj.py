import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr, mannwhitneyu
D=pd.read_csv('demo_by_type.csv').set_index('id')
D['female']=(D.sex=='여자').astype(int)
P=pd.read_csv('person_period_group_phi.csv')
imm=P[P.group.isin(['sns','content','game'])].groupby(['id','period']).phi_recent.sum().unstack()
D['imm_pre']=imm['base']; D['imm_chg']=imm['wk3']-imm['base']
F=P[P.period=='base'].copy(); F['a']=F.phi.abs()
sh=F.pivot_table(index='id',columns='group',values='a'); D['fshare']=sh['functional']/sh.sum(1)
# per-person functional slope
L=pd.read_csv('paperviz_long_tr.csv'); L=L[(L.period=='base')&(L.row=='Functional use, recent 4 h')]
D['fslope']=L.groupby('id').apply(lambda x: np.polyfit(np.log1p(x.val),x.phi,1)[0] if x.val.gt(0).sum()>=3 else np.nan)
D['type']=pd.Categorical(D['type'],['nonresponder','fading','sustained'])
D=D.reset_index()
def perm_strat(df,y,ga,gb,strat,n=10000,seed=0):
    s=df[df.type.isin([ga,gb])].dropna(subset=[y]).copy(); rng=np.random.default_rng(seed)
    obs=s[s.type==ga][y].mean()-s[s.type==gb][y].mean(); lab=s.type.values.copy(); cnt=0
    for _ in range(n):
        l=lab.copy()
        for k,idx in s.groupby(strat).indices.items(): l[idx]=rng.permutation(l[idx])
        cnt+=abs(s[y][l==ga].mean()-s[y][l==gb].mean())>=abs(obs)
    return obs,(cnt+1)/(n+1)
D['agegrp']=pd.qcut(D.age,2,labels=['young','old'])
print('== 1. sustained immersive drop, adjusted')
m=smf.ols('imm_chg ~ C(type) + female + age + student',D).fit(cov_type='HC3'); print(m.summary().tables[1])
for st in ['female','agegrp','student']:
    print(st, 'sust vs non', perm_strat(D,'imm_chg','sustained','nonresponder',st), 'sust vs fad', perm_strat(D,'imm_chg','sustained','fading',st))
print('== 2. functional share ~ SAS adjusted')
print(smf.ols('fshare ~ sas_total + female + age + student',D).fit(cov_type='HC3').summary().tables[1])
print('== 3. functional slope ~ SAS adjusted')
print(smf.ols('fslope ~ sas_total + female + age + student',D).fit(cov_type='HC3').summary().tables[1])
print('== 4. direct demographic relations')
for y in ['imm_pre','imm_chg','fshare','fslope','sas_total']:
    d=D.dropna(subset=[y]); r=spearmanr(d.age,d[y]); u=mannwhitneyu(d[d.female==1][y],d[d.female==0][y])
    print(y,'age rho %.2f p %.3f | sex F med %.2f M med %.2f p %.3f'%(r[0],r[1],d[d.female==1][y].median(),d[d.female==0][y].median(),u.pvalue))
print('== 5. within-gender')
for g,d in D.groupby('female'):
    a=d[d.type=='sustained'].imm_chg; b=d[d.type=='nonresponder'].imm_chg
    print('female' if g else 'male', len(a),len(b),'sust med %.2f non med %.2f p %.3f'%(a.median(),b.median(),mannwhitneyu(a,b).pvalue))
D[['id','imm_chg','fshare','fslope']].to_csv('demo_adj_person.csv',index=False)
