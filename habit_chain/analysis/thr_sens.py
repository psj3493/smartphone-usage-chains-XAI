import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import mannwhitneyu, kruskal, wilcoxon, spearmanr
rng=np.random.default_rng(0)
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
A=pd.read_parquet('inputs/app_sessions.parquet'); A=A[A.id.isin(typ.index)]
A=A[A.group!='SYS'] if 'SYS' in A.group.unique() else A
A=A.sort_values(['id','start'])
A['next_scr']=A.groupby('id').scr.shift(-1)
A['day']=(A.start.dt.normalize()-A.iv_start).dt.days
HF=pd.read_csv('inputs/hourly_features.csv',usecols=['id','day','valid_day','observed'])
cov=HF.groupby(['id','day'])['observed'].mean().rename('cov').reset_index()
print('== data facts')
print('record duration quantiles (min):',(A.dur_s.quantile([.5,.9,.95,.99,.999])/60).round(1).to_dict(),' share>30min %.4f'%(A.dur_s>1800).mean())
print('daily coverage quantiles:',cov['cov'].quantile([.05,.1,.25,.5]).round(3).to_dict(),' share days>=0.9 %.3f, >=0.8 %.3f'%((cov['cov']>=.9).mean(),(cov['cov']>=.8).mean()))
IMM={'SNS','CONTENT','GAME'}; FUN={'MSG','INFO','LIFE'}
def indicators(G=300,cap=1800,vcut=0.9):
    a=A.copy(); a['d']=a.dur_s.clip(upper=cap)/60
    a['tr']=(a.next_app.notna())&(a.next_scr==a.scr)&(a.gap_s<=G)&(a.next_app!=a.app)
    a['imm_tr']=a.tr&a.group.isin(IMM)&a.next_group.isin(IMM)
    v=cov[cov['cov']>=vcut][['id','day']]; a=a.merge(v,on=['id','day'])
    a['per']=np.where(a.day<0,'base',np.where(a.day<=6,'wk1',np.where(a.day<=13,'wk2','wk3')))
    g=a.groupby(['id','per']).agg(use=('d','sum'),fun=('d',lambda x: x[a.loc[x.index,'group'].isin(FUN)].sum()),sns=('d',lambda x: x[a.loc[x.index,'group']=='SNS'].sum()),
        n=('d','size'),it=('imm_tr','sum'))
    I=pd.DataFrame({'min_per_session':g.use/g.n,'functional_share':g.fun/g.use,'imm_chain_per_h':g.it/(g.use/60),'sns_share':g.sns/g.use}).reset_index()
    return I
def contrasts(I):
    out={}
    for c in ['min_per_session','functional_share','imm_chain_per_h','sns_share']:
        w=I.pivot(index='id',columns='per',values=c); d=(w['wk3']-w['base']); t=d.index.map(typ)
        out[c]=dict(sus=d[t=='sustained'].median(),fad=d[t=='fading'].median(),non=d[t=='nonresponder'].median(),
            p_sus_non=mannwhitneyu(d[t=='sustained'].dropna(),d[t=='nonresponder'].dropna()).pvalue,
            p_fad_non=mannwhitneyu(d[t=='fading'].dropna(),d[t=='nonresponder'].dropna()).pvalue)
    return out
rows=[]
for name,kw in [('main (5 min, 30 min, 90%)',{}),('gap 1 min',{'G':60}),('cap 10 min',{'cap':600}),('cap 60 min',{'cap':3600}),('valid day 80%',{'vcut':0.8})]:
    C=contrasts(indicators(**kw))
    for c,v in C.items(): rows.append((name,c,v['sus'],v['fad'],v['non'],v['p_sus_non'],v['p_fad_non']))
R=pd.DataFrame(rows,columns=['setting','indicator','d_sus','d_fad','d_non','p_sus_vs_non','p_fad_vs_non']); print(R.round(3).to_string(index=False)); R.to_csv('thr_rawlog_sens.csv',index=False)
# short-check threshold: correlation of hourly counts
S=pd.read_parquet('inputs/screen_sessions.parquet'); S=S[S.id.isin(typ.index)]; S['h']=S.ts.dt.floor('h')
cnt=S.groupby(['id','h']).len_s.agg(c10=lambda x:(x<10).sum(),c15=lambda x:(x<15).sum(),c30=lambda x:(x<30).sum())
print('check count corr (hour level) 10s~15s %.3f, 10s~30s %.3f'%(spearmanr(cnt.c10,cnt.c15)[0],spearmanr(cnt.c10,cnt.c30)[0]))
pc=cnt.groupby('id').mean(); print('person-level corr 10~30 %.3f'%spearmanr(pc.c10,pc.c30)[0])
