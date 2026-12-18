import pandas as pd, numpy as np, glob, os, json
from scipy.stats import spearmanr, chi2, kruskal
EXCL={'p161'}  # paper analysis set excludes p161 (device)
s=pd.read_csv('survey_raw.csv',encoding='utf-8-sig',dtype=str)
mp={'전혀 그렇지 않다.':1,'그렇지 않다.':2,'약간 그렇지 않다.':3,'약간 그렇다.':4,'그렇다.':5,'매우 그렇다.':6}
logs={os.path.basename(f)[:4]:f for f in glob.glob('logs/*.csv')}
s=s[s.iloc[:,0].isin(set(logs)-EXCL)].reset_index(drop=True)
ids=s.iloc[:,0].values; n=len(ids)
A=s.iloc[:,10:43].apply(lambda c:c.str.strip().map(mp)).values.astype(float)
H=s.iloc[:,43:55].apply(lambda c:c.str.strip().map(mp)).values.astype(float)
R={'n':n}
def alpha(X): k=X.shape[1]; return k/(k-1)*(1-X.var(0,ddof=1).sum()/X.sum(1).var(ddof=1))
def sb(X): o=X[:,::2].sum(1); e=X[:,1::2].sum(1); r=np.corrcoef(o,e)[0,1]; return 2*r/(1+r)
def itc(X): return min(np.corrcoef(X[:,i],np.delete(X,i,1).sum(1))[0,1] for i in range(X.shape[1]))
def pa(X):
    C=np.corrcoef(X,rowvar=False); ev=np.sort(np.linalg.eigvalsh(C))[::-1]; rng=np.random.default_rng(0)
    sim=np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.normal(size=X.shape),rowvar=False)))[::-1] for _ in range(1000)])
    return int((ev>np.percentile(sim,95,0)).sum()), ev[0]/X.shape[1]*100
for nm,X in [('SAS',A),('SRHI',H)]:
    t=X.sum(1); nf,pv=pa(X)
    R[nm]=dict(mean=t.mean(),sd=t.std(ddof=1),med=np.median(t),mn=t.min(),mx=t.max(),alpha=alpha(X),sb=sb(X),itc=itc(X),nf=nf,pv=pv)
# careless
def longstring(r):
    b=c=1
    for i in range(1,len(r)): c=c+1 if r[i]==r[i-1] else 1; b=max(b,c)
    return b
X=np.hstack([A,H]); ls=np.array([longstring(r) for r in X]); irv=A.std(1,ddof=1)
mode=np.array([pd.Series(r).value_counts().iloc[0]/len(r) for r in X])
mu=A.mean(0); Si=np.linalg.pinv(np.cov(A,rowvar=False)); D2=np.array([(r-mu)@Si@(r-mu) for r in A]); pD=1-chi2.cdf(D2,33)
C=np.corrcoef(A,rowvar=False); pairs=[(i,j) for i in range(33) for j in range(i+1,33) if C[i,j]>.60]
ps=np.array([np.corrcoef(A[k,[p[0] for p in pairs]],A[k,[p[1] for p in pairs]])[0,1] for k in range(n)])
cl=pd.DataFrame(dict(id=ids,ls=ls,irv=irv,mode=mode,pD=pD,ps=ps,SAS=A.sum(1)))
R['npairs']=len(pairs)
for c in ['ls','irv','mode','pD','ps']: R['cl_'+c]=(np.median(cl[c]),cl[c].min(),cl[c].max())
R['flag_ls']=cl[cl.ls>=20].id.tolist(); R['flag_irv']=cl[cl.irv<.5].id.tolist(); R['flag_mode']=cl[cl['mode']>=.80].id.tolist(); R['flag_pD']=cl[cl.pD<.001].id.tolist(); R['flag_ps']=cl[cl.ps<0].id.tolist()
sus=['p015','p032','p110']
# behaviour
cat={'messenger':['카카오톡','com.kakao.talk','메시지','org.telegram.messenger','com.samsung.android.messaging','LINE','jp.naver.line.android']}
inv={a:k for k,v in cat.items() for a in v}
Lc=['One UI 홈','bitpit.launcher','com.teslacoilsw.launcher','POCO 런처','시스템 UI','Android 시스템','IntentResolver','권한 관리자']
rows=[]
for i in ids:
    d=pd.read_csv(logs[i],usecols=['timestamp','screen_state','top_app','intervention_yn'],encoding='utf-8-sig',dtype=str)
    d['ts']=pd.to_datetime(d.timestamp); d=d.sort_values('ts',kind='stable')
    iv=d.loc[d.intervention_yn.notna(),'ts'].min().normalize(); d=d[d.ts<iv]
    e=d[d.top_app.notna()|d.screen_state.notna()].copy()
    e['ev']=np.where(e.top_app.notna(),e.top_app,np.where(e.screen_state.str.endswith('OFF'),'__OFF','__ON'))
    e['dur']=(e.ts.shift(-1)-e.ts).dt.total_seconds().clip(upper=1800)
    a=e[~e.ev.str.startswith('__')&~e.ev.isin(Lc)]
    ss=e[e.ev.isin(['__ON','__OFF'])]; ss=ss[ss.ev!=ss.ev.shift()].copy(); ss['len']=(ss.ts.shift(-1)-ss.ts).dt.total_seconds(); on=ss[ss.ev=='__ON']
    scr=on.len.clip(upper=3*3600).sum()/60/14
    nt=a[a.ts.dt.hour<6]
    rows.append(dict(id=i,screen_min=scr,app_min=a.dur.sum()/60/14,night_min=nt.dur.sum()/60/14,sessions=len(on)/14,short=(on.len<10).sum()/14,
        msg=a[a.ev.map(inv).eq('messenger')].dur.sum()/a.dur.sum()))
B=pd.DataFrame(rows)
g=pd.read_csv('merged_basic.csv')[['id','q4o','q8','age','sex']]
Q=pd.DataFrame(A,columns=[f'i{k}' for k in range(1,34)]); Q['id']=ids; Q['SAS']=A.sum(1); Q['SRHI']=H.sum(1)
Q['sleep_h']=pd.to_numeric(s.iloc[:,9],errors='coerce').values
Q['overuse']=Q[[f'i{k}' for k in range(22,31)]].mean(1); Q['relation']=Q[[f'i{k}' for k in range(17,22)]].mean(1)
M=Q.merge(B,on='id').merge(g,on='id')
def rr(a,b,df=M): r=spearmanr(df[a],df[b]); return (round(r.statistic,2),r.pvalue,len(df))
def part(a,b,z='age',df=M):
    y=df[a].rank().values; x=df[b].rank().values; zz=df[z].rank().values
    ry=y-np.polyval(np.polyfit(zz,y,1),zz); rx=x-np.polyval(np.polyfit(zz,x,1),zz); r=spearmanr(ry,rx); return (round(r.statistic,2),r.pvalue)
R['conv_srhi']=rr('SAS','SRHI')
kq=M.groupby('q8').SAS.agg(['count','median']); R['q8']=kq.to_dict(); R['q8_kw']=kruskal(*[g.SAS.values for _,g in M.groupby('q8')]).pvalue
R['age']=rr('SAS','age'); R['sex']=M.groupby('sex').SAS.agg(['count','mean','std']).round(1).to_dict()
use={}
for v in ['screen_min','app_min','sessions','short','night_min','q4o']:
    use[v]=dict(SAS=rr('SAS',v),SASp=part('SAS',v),SRHI=rr('SRHI',v),SAS_ex=rr('SAS',v,M[~M.id.isin(sus)]))
R['use']=use
crit={'i3_night':rr('i3','night_min'),'i3_sleep':rr('i3','sleep_h'),'i31_short':rr('i31','short'),'i31_sess':rr('i31','sessions'),
 'overuse_app':rr('overuse','app_min'),'relation_msg':rr('relation','msg'),'i22_app':rr('i22','app_min')}
R['crit']=crit
for c in ['app_min','screen_min','sessions','short','night_min']: R['desc_'+c]=(M[c].median(),M[c].quantile(.25),M[c].quantile(.75))
lv=pd.cut(M.SAS/33,[0,3.5,4.5,7],right=False,labels=['L','M','H']); R['lv']=lv.value_counts().sort_index().to_dict()
R['lv_app']=M.groupby(lv,observed=True).app_min.median().round(0).to_dict(); R['lv_sas']=M.groupby(lv,observed=True).SAS.agg(['min','max']).to_dict()
t=M.SAS.quantile([1/3,2/3]).values; tl=pd.cut(M.SAS,[-1,t[0],t[1],999],labels=['L','M','H']); R['tert']=(t.tolist(),tl.value_counts().sort_index().to_dict(),float((tl.astype(str)==lv.astype(str)).mean()))
R['cl_sus']=cl[cl.id.isin(sus)].round(2).to_dict('records')
print(json.dumps(R,ensure_ascii=False,default=lambda o:float(o) if hasattr(o,'__float__') else str(o),indent=0))
M.to_csv('final_M.csv',index=False)
