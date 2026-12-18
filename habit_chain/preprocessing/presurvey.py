import pandas as pd, glob, os, sys
from scipy.stats import spearmanr
out=[]
for f in sorted(glob.glob('logs/*.csv')):
    d=pd.read_csv(f,usecols=['timestamp','screen_state','intervention_yn'],encoding='utf-8-sig',low_memory=False)
    d['ts']=pd.to_datetime(d.timestamp); d=d.sort_values('ts')
    iv=d.loc[d.intervention_yn.notna(),'ts'].min().normalize()
    s=d[d.screen_state.notna()][['ts','screen_state']]
    s=s[s.screen_state.ne(s.screen_state.shift())]
    s['nxt']=s.ts.shift(-1); s=s[s.screen_state.str.endswith('ON')]
    s['dur']=(s.nxt-s.ts).dt.total_seconds().clip(upper=3*3600)/60
    b=s[s.ts<iv]; v=s[s.ts>=iv]
    out.append(dict(id=os.path.basename(f)[:4],base_min_day=b.dur.sum()/14,iv_min_day=v.dur.sum()/21,base_sessions_day=len(b)/14))
r=pd.DataFrame(out)
q=pd.read_csv(sys.argv[1],encoding='utf-8-sig'); q.columns=['id','sex','age','job','consent','q1','q2','q3','q4','q5','q6','q7','q8','q9','src']
m=r.merge(q,on='id',how='left')
order={'3시간 이상 5시간 미만':1,'5시간 이상 7시간 미만':2,'7시간 이상 10시간 미만':3,'10시간 이상':4}
m['q4o']=m.q4.map(order)
print('matched',m.sex.notna().sum(),'/',len(r)); print('not in logs:',sorted(set(q.id)-set(r.id)))
print(m.groupby('q4')[['base_min_day']].agg(['count','median','mean']).round(0))
print('spearman self-report vs logged',spearmanr(m.q4o,m.base_min_day,nan_policy='omit'))
print(m[['base_min_day','iv_min_day','base_sessions_day','age']].describe().round(1))
print('age<20',m[m.age<20].id.tolist())
for c in ['q5','q6','q7','q9']: print(c,m.loc[m[c]=='예','id'].tolist())
print(m.sex.value_counts().to_dict(), m.job.value_counts().to_dict())
print('iv/base ratio median',(m.iv_min_day/m.base_min_day).median().round(2))
m.to_csv('merged_basic.csv',index=False)
