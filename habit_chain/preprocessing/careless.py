import pandas as pd, numpy as np
from scipy.stats import chi2, spearmanr
s=pd.read_csv('survey_raw.csv',encoding='utf-8-sig',dtype=str)
m={'전혀 그렇지 않다.':1,'그렇지 않다.':2,'약간 그렇지 않다.':3,'약간 그렇다.':4,'그렇다.':5,'매우 그렇다.':6}
ids=s.iloc[:,0].values
A=s.iloc[:,10:43].apply(lambda c:c.str.strip().map(m)).values.astype(float)
H=s.iloc[:,43:55].apply(lambda c:c.str.strip().map(m)).values.astype(float)
X=np.hstack([A,H])
def longstring(r):
    best=cur=1
    for i in range(1,len(r)):
        cur=cur+1 if r[i]==r[i-1] else 1; best=max(best,cur)
    return best
ls=np.array([longstring(r) for r in X]); ls33=np.array([longstring(r) for r in A])
irv=A.std(1,ddof=1)
mu=A.mean(0); S=np.cov(A,rowvar=False); Si=np.linalg.pinv(S)
D2=np.array([(r-mu)@Si@(r-mu) for r in A]); pD=1-chi2.cdf(D2,33)
# psychometric synonyms: item pairs r>.60
C=np.corrcoef(A,rowvar=False); pairs=[(i,j) for i in range(33) for j in range(i+1,33) if C[i,j]>.60]
ps=np.array([np.corrcoef(A[k,[p[0] for p in pairs]],A[k,[p[1] for p in pairs]])[0,1] if A[k].std()>0 else np.nan for k in range(len(A))])
# mode share
modeshare=np.array([pd.Series(r).value_counts().iloc[0]/len(r) for r in X])
d=pd.DataFrame(dict(id=ids,longstr45=ls,longstr33=ls33,irv=irv.round(2),mahal_p=pD.round(4),psyn=ps.round(2),modeshare=modeshare.round(2),SAS=A.sum(1)))
print('synonym pairs:',len(pairs))
print(d.describe().round(2).T[['mean','50%','min','max']])
flag=(d.longstr45>=20)|(d.mahal_p<.001)|(d.psyn<0)|(d.irv<0.5)
d['flags']=((d.longstr45>=20).astype(int)+(d.mahal_p<.001).astype(int)+(d.psyn<0).astype(int)+(d.irv<0.5).astype(int))
print(d[flag].sort_values('flags',ascending=False).to_string(index=False))
# parallel analysis
ev=np.sort(np.linalg.eigvalsh(C))[::-1]
rng=np.random.default_rng(0); sim=np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.normal(size=A.shape),rowvar=False)))[::-1] for _ in range(500)])
thr=np.percentile(sim,95,axis=0); print('eig top6',ev[:6].round(2),'PA thr',thr[:6].round(2),'n factors',int((ev>thr).sum()), 'first eig %var',round(ev[0]/33*100,1))
# split half
odd=A[:,::2].sum(1); even=A[:,1::2].sum(1); r=np.corrcoef(odd,even)[0,1]; print('odd-even r',round(r,3),'SB',round(2*r/(1+r),3))
d.to_csv('careless.csv',index=False)
