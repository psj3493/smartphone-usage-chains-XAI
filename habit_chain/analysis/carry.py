"""Model-free check: does immersive use carry over to next-hour immersive use, pre vs wk3, by type?"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon, mannwhitneyu
IMM=['SNS','CONTENT','GAME']
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[(H.in_analysis==1)&(H.valid_day==1)]
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
H['t']=H.day*24+H.hour_of_day; H=H.sort_values(['id','t'])
H['imm']=H[[f'use_{g}' for g in IMM]].sum(1)
H['period']=pd.cut(H.day,[-15,-1,6,13,20],labels=['base','wk1','wk2','wk3']).astype(str)
out=[]
for TH in [1,5]:
  for L in [1,4]:
    G=[]
    for i,d in H.groupby('id'):
        s=d.set_index('t').imm
        full=s.reindex(range(s.index.min(),s.index.max()+1))
        prev=full.rolling(L,min_periods=L).sum().shift(1)  # last L hours
        nxt=full
        df=pd.DataFrame({'prev':prev,'nxt':nxt}).dropna()
        df=df.join(d.set_index('t')[['period']],how='inner')
        df['cue']=df.prev>=TH*L if L==1 else df.prev>=TH
        df['y']=df.nxt>=TH
        for per,g in df.groupby('period'):
            a=g[g.cue].y.mean(); b=g[~g.cue].y.mean()
            G.append((i,per,a,b,a-b,g.cue.mean(),g[g.cue].nxt.mean()))
    G=pd.DataFrame(G,columns=['id','period','p_cue','p_nocue','lift','cue_rate','nxt_min_cue']); G['type']=G.id.map(typ)
    for m in ['lift','p_cue','cue_rate']:
        W=G.pivot(index='id',columns='period',values=m); W['type']=typ.reindex(W.index)
        W['chg']=W.wk3-W.base
        r={'th':TH,'L':L,'metric':m}
        for t in ['sustained','fading','nonresponder']:
            w=W[W.type==t].dropna(subset=['base','wk3'])
            r[t]=f"{w.base.median():.3f}->{w.wk3.median():.3f} (p={wilcoxon(w.base,w.wk3).pvalue:.3f}, n={len(w)})"
        s=W[W.type=='sustained'].chg.dropna()
        r['S-F']=round(mannwhitneyu(s,W[W.type=='fading'].chg.dropna()).pvalue,3)
        r['S-N']=round(mannwhitneyu(s,W[W.type=='nonresponder'].chg.dropna()).pvalue,3)
        out.append(r)
    if TH==5 and L==1: G.to_csv('carry_person.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
print(pd.DataFrame(out).to_string(index=False))
