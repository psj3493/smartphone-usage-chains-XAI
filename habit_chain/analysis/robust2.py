import pandas as pd, numpy as np, statsmodels.formula.api as smf
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr, pearsonr, rankdata
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
L=pd.read_csv('paperviz_long_tr.csv')
IM=['SNS chain, recent 4 h','Content chain, recent 4 h','Game chain, recent 4 h']
def person(rows,pers):
    S=L[L.row.isin(rows)&L.period.isin(pers)]; out=[]
    for (pid,per),g in S.groupby(['id','period']):
        x=np.log1p(g.val); y=g.phi
        s=np.polyfit(x,y,1)[0] if (x>0).sum()>=3 and x.std()>0 else np.nan
        out.append((pid,per,g.groupby('win').val.sum().mean(),s))
    O=pd.DataFrame(out,columns=['id','per','expo','slope'])
    return O.pivot_table(index='id',columns='per',values=['expo','slope'])
W=person(IM,['base','wk3']); W.columns=[a+'_'+b for a,b in W.columns]; W['type']=W.index.map(typ)
W['dexpo']=W.expo_wk3-W.expo_base; W['dslope']=W.slope_wk3-W.slope_base
print('== exposure / sensitivity by type (median pre, wk3, Wilcoxon p)')
for t in ['sustained','fading','nonresponder']:
    w=W[W.type==t]
    for v in ['expo','slope']:
        m=w[v+'_base'].notna()&w[v+'_wk3'].notna()
        print(t,v,'%.2f -> %.2f p=%.3f n=%d'%(w[v+'_base'][m].median(),w[v+'_wk3'][m].median(),wilcoxon(w[v+'_base'][m],w[v+'_wk3'][m]).pvalue,m.sum()))
for v in ['dexpo','dslope']:
    s=W[W.type=='sustained'][v].dropna()
    for b in ['fading','nonresponder']: print(v,'sust vs',b,'MWU p=%.3f'%mannwhitneyu(s,W[W.type==b][v].dropna()).pvalue)
# baseline use
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig',usecols=['id','day','use_total','observed'])
D=H.groupby(['id','day']).agg(u=('use_total','sum'),cov=('observed','mean')).reset_index(); D=D[D['cov']>=.9]
bu=(D[D.day<0].groupby('id').u.mean()/60).rename('base_use')
Dm=pd.read_csv('demo_by_type.csv'); Dm['female']=(Dm.sex=='여자').astype(int)
X=Dm.merge(pd.read_csv('demo_adj_person.csv'),on='id').merge(bu,left_on='id',right_index=True)
P=pd.read_csv('person_period_group_phi.csv'); imm=P[P.group.isin(['sns','content','game'])].groupby(['id','period']).phi_recent.sum().unstack()
X['imm_pre']=X.id.map(imm['base'])
X['type']=pd.Categorical(X['type'],['nonresponder','fading','sustained'])
print('== imm change ~ type + baseline use (+ imm_pre) ')
for f in ['imm_chg ~ C(type) + base_use','imm_chg ~ C(type) + base_use + imm_pre','imm_chg ~ C(type) + base_use + female + age + student']:
    m=smf.ols(f,X).fit(cov_type='HC3'); print(f); print(m.params.round(3).to_dict()); print({k:round(v,4) for k,v in m.pvalues.items()})
# regression to mean: within sustained? compare among all: imm_chg ~ imm_pre slope by type
print('== RQ3 slope ~ SAS + baseline functional use + baseline total use')
F=person(['Functional use, recent 4 h'],['base']); fexp=F[('expo','base')].rename('f_expo')
X=X.merge(fexp,left_on='id',right_index=True)
def pc(x,y,cov):
    d=X.dropna(subset=[x,y]+cov); R=rankdata; Z=np.column_stack([np.ones(len(d))]+[R(d[c]) for c in cov])
    f=lambda v: R(d[v])-Z@np.linalg.lstsq(Z,R(d[v]),rcond=None)[0]; return pearsonr(f(x),f(y))
print('raw',spearmanr(X.sas_total,X.fslope,nan_policy='omit'))
print('ctrl f_expo',pc('sas_total','fslope',['f_expo']))
print('ctrl base_use',pc('sas_total','fslope',['base_use']))
print('ctrl f_expo+base_use+age+female+student',pc('sas_total','fslope',['f_expo','base_use','age','female','student']))
print('SAS-f_expo',spearmanr(X.sas_total,X.f_expo))
W.to_csv('expo_sens.csv')
