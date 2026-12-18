import pandas as pd, numpy as np, glob, os
from scipy.stats import spearmanr, pearsonr
L=['One UI 홈','bitpit.launcher','com.teslacoilsw.launcher','POCO 런처','시스템 UI','Android 시스템','IntentResolver','권한 관리자']
rows=[]
for f in sorted(glob.glob('inputs/logs/*.csv')):
    d=pd.read_csv(f,usecols=['timestamp','screen_state','top_app','intervention_yn'],encoding='utf-8-sig',dtype=str)
    d['ts']=pd.to_datetime(d.timestamp); d=d.sort_values('ts',kind='stable')
    iv=d.loc[d.intervention_yn.notna(),'ts'].min().normalize()
    e=d[d.top_app.notna()|d.screen_state.notna()].copy()
    e['ev']=np.where(e.top_app.notna(),e.top_app,np.where(e.screen_state.str.endswith('OFF'),'__OFF','__ON'))
    e['dur']=(e.ts.shift(-1)-e.ts).dt.total_seconds().clip(upper=1800)
    a=e[~e.ev.str.startswith('__')&~e.ev.isin(L)]
    b=a[a.ts<iv]; v=a[a.ts>=iv]
    night=b[b.ts.dt.hour.isin([0,1,2,3,4])]
    # app switches: consecutive distinct non-launcher apps within 5 min, baseline
    bb=e[e.ts<iv]; bb=bb[~bb.ev.isin(L)]
    sw=((bb.ev!=bb.ev.shift())&~bb.ev.str.startswith('__')&~bb.ev.shift().fillna('__').str.startswith('__')&((bb.ts-bb.ts.shift()).dt.total_seconds()<300)).sum()
    rows.append(dict(id=os.path.basename(f)[:4],app_min_day=b.dur.sum()/60/14,iv_app_min_day=v.dur.sum()/60/21,
        night_min_day=night.dur.sum()/60/14,launches_day=len(b)/14,switch_day=sw/14))
r=pd.DataFrame(rows).merge(pd.read_csv('inputs/scores.csv'),on='id').merge(pd.read_csv('inputs/merged_basic.csv')[['id','base_min_day','age']],on='id')
r['chg']=r.iv_app_min_day/r.app_min_day-1
def pres(y,x,z):
    import numpy as np
    ry=y-np.polyval(np.polyfit(z,y,1),z); rx=x-np.polyval(np.polyfit(z,x,1),z); return spearmanr(ry,rx)
for x in ['base_min_day','app_min_day','night_min_day','launches_day','switch_day','chg']:
    s=spearmanr(r.SAS33,r[x]); p=pearsonr(r.SAS33,r[x]); h=spearmanr(r.SRHI12,r[x])
    pc=pres(r.SAS33.values,r[x].values,r.age.values)
    print(f'{x:15s} SAS rho={s.statistic:.2f} p={s.pvalue:.3f} | r={p.statistic:.2f} | age-partial rho={pc.statistic:.2f} p={pc.pvalue:.3f} | SRHI rho={h.statistic:.2f} p={h.pvalue:.3f}')
print(r.groupby('lvl')[['app_min_day','launches_day','switch_day']].median().round(0))
r.to_csv('inputs/usage_scores.csv',index=False)
