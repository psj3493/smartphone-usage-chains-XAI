"""Pre-specified behaviour indicators (from raw-log-derived hourly table), tested for type differences
in baseline level and in change (wk1/wk3 - baseline) with person-level permutation tests + FDR."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from statsmodels.stats.multitest import multipletests
GR=['MSG','SNS','CONTENT','GAME','INFO','LIFE']; IMM=['SNS','CONTENT','GAME']
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[(H.in_analysis==1)&(H.valid_day==1)]
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
H['period']=pd.cut(H.day,[-15,-1,6,13,20],labels=['base','wk1','wk2','wk3']).astype(str)
H['eve']=H.hour_of_day>=18
H['imm_tr']=H[[f'tr_{a}_{b}' for a in IMM for b in IMM]].sum(1)
H['cs']=H.tr_CONTENT_SNS; H['sc']=H.tr_SNS_CONTENT; H['ms']=H.tr_MSG_SNS
H['eve_imm']=np.where(H.eve,H[[f'use_{g}' for g in IMM]].sum(1),0)
S=H.groupby(['id','period']).agg(use=('use_total','sum'),content=('use_CONTENT','sum'),sns=('use_SNS','sum'),game=('use_GAME','sum'),
  msgu=('use_MSG','sum'),info=('use_INFO','sum'),life=('use_LIFE','sum'),imm_tr=('imm_tr','sum'),cs=('cs','sum'),sc=('sc','sum'),ms=('ms','sum'),
  eve_imm=('eve_imm','sum'),sess=('app_sessions','sum'))
I=pd.DataFrame(index=S.index)
I['content_share']=S.content/S.use; I['sns_share']=S.sns/S.use; I['game_share']=S.game/S.use
I['functional_share']=(S['msgu']+S['info']+S['life'])/S.use
I['immersive_chain_per_h']=S.imm_tr/(S.use/60); I['content_to_sns_per_h']=S.cs/(S.use/60); I['msg_to_sns_per_h']=S.ms/(S.use/60)
I['evening_immersive_share']=S.eve_imm/S.use; I['min_per_app_session']=S.use/S.sess
I=I.reset_index(); ids=sorted(typ.index); T=typ.loc[ids].values
def perm(v,a,b,n=10000,rng=np.random.default_rng(0)):
    v=np.asarray(v,float); sel=((T==a)|(T==b))&~np.isnan(v); vv,ll=v[sel],T[sel]
    obs=vv[ll==a].mean()-vv[ll==b].mean(); null=np.array([(lambda p:vv[p==a].mean()-vv[p==b].mean())(rng.permutation(ll)) for _ in range(n)])
    return obs,(np.abs(null)>=abs(obs)).mean()
rows=[]; desc=[]
for c in [c for c in I.columns if c not in ('id','period')]:
    w=I.pivot(index='id',columns='period',values=c).reindex(ids)
    for per in ['base','wk1','wk3']:
        desc.append((c,per,*[w[per][T==t].median() for t in ['sustained','fading','nonresponder']]))
    tests=[('baseline',w['base'])]+[(f'change {p}',w[p]-w['base']) for p in ['wk1','wk3']]
    for tn,v in tests:
        for a,b in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]:
            o,p=perm(v.values,a,b); rows.append((c,tn,f'{a} - {b}',o,p))
R=pd.DataFrame(rows,columns=['indicator','test','contrast','diff','p']); R['q']=multipletests(R.p,method='fdr_bh')[1]
D=pd.DataFrame(desc,columns=['indicator','period','sustained','fading','nonresponder'])
pd.set_option('display.width',200)
print(D.round(3).to_string(index=False))
print('\n tests',len(R),'p<.05',(R.p<.05).sum(),'q<.10',(R.q<.10).sum())
print(R[R.p<.05].sort_values('p').round(4).to_string(index=False))
R.to_csv('behav_tests.csv',index=False); D.to_csv('behav_desc.csv',index=False); I.to_csv('behav_indicators.csv',index=False)
