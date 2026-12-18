import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon, mannwhitneyu
IMM=['SNS','CONTENT','GAME']
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[(H.in_analysis==1)&(H.valid_day==1)]
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
H['imm']=H[[f'use_{g}' for g in IMM]].sum(1)
H['period']=pd.cut(H.day,[-15,-1,6,13,20],labels=['base','wk1','wk2','wk3']).astype(str)
H=H[H.period.isin(['base','wk3'])]
def lift(s,L=4,TH=5):
    full=s.reindex(range(s.index.min(),s.index.max()+1))
    prev=full.rolling(L,min_periods=L).sum().shift(1); df=pd.DataFrame({'p':prev,'n':full}).dropna()
    if len(df)==0: return np.nan
    c=df.p>=TH; y=df.n>=TH
    if c.sum()==0 or (~c).sum()==0: return np.nan
    return y[c].mean()-y[~c].mean()
rng=np.random.default_rng(1); B=200; rows=[]
for (i,per),d in H.groupby(['id','period']):
    d=d.copy(); d['t']=d.day*24+d.hour_of_day; s=d.set_index('t').imm
    obs=lift(s)
    nulls=[]
    for b in range(B):
        sh=d.copy()
        sh['imm']=sh.groupby('hour_of_day').imm.transform(lambda v: rng.permutation(v.values))
        nulls.append(lift(sh.set_index('t').imm))
    rows.append((i,per,obs,np.nanmean(nulls)))
R=pd.DataFrame(rows,columns=['id','period','obs','null']); R['excess']=R.obs-R.null; R['type']=R.id.map(typ)
R.to_csv('carry_null.csv',index=False)
for m in ['obs','null','excess']:
    W=R.pivot(index='id',columns='period',values=m); W['type']=typ.reindex(W.index); W['chg']=W.wk3-W.base
    out=[]
    for t in ['sustained','fading','nonresponder']:
        w=W[W.type==t].dropna(subset=['base','wk3'])
        out.append(f"{t}: {w.base.median():.3f}->{w.wk3.median():.3f} (p={wilcoxon(w.base,w.wk3).pvalue:.3f})")
    s=W[W.type=='sustained'].chg.dropna()
    print(m,' | '.join(out),'| S-F p=%.3f S-N p=%.3f'%(mannwhitneyu(s,W[W.type=='fading'].chg.dropna()).pvalue,mannwhitneyu(s,W[W.type=='nonresponder'].chg.dropna()).pvalue))
