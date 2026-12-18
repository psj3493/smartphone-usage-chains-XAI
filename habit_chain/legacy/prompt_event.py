"""Event study around each intervention prompt: app use in the 30 min before vs after the prompt, by app type,
contrasted with the same clock minutes on preintervention days (pseudo-prompts)."""
import numpy as np, pandas as pd, glob, os, warnings; warnings.filterwarnings('ignore')
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
S=pd.read_parquet('inputs/app_sessions.parquet')
IMM={'SNS','CONTENT','GAME'}; FUN={'MSG','INFO','LIFE'}
first=pd.read_parquet('inputs/events.parquet',columns=['id','ts']).groupby('id').ts.min().dt.normalize()
rows=[]
for f in sorted(glob.glob('inputs/logs/*.csv')):
    pid=os.path.basename(f)[:4]
    if pid not in typ.index: continue
    r=pd.read_csv(f,usecols=['timestamp_ms','intervention_yn'],dtype=str); r=r[r.intervention_yn.notna()]
    t=pd.to_datetime(pd.to_numeric(r.timestamp_ms),unit='ms',utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None).sort_values()
    t=t[t.diff().dt.total_seconds().fillna(1e9)>600]          # one prompt per 10-min cluster
    t0=first[pid]; N=35*1440
    imm=np.zeros(N+60); fun=np.zeros(N+60)
    s=S[S.id==pid]
    for st,dur,g in zip(s.start,s.dur_s,s.group):
        a=(st-t0).total_seconds()/60; e=a+dur/60
        if a<0 or a>=N: continue
        arr=imm if g in IMM else (fun if g in FUN else None)
        if arr is None: continue
        i0=int(a); i1=int(min(e,N+59))
        if i0==i1: arr[i0]+=e-a
        else:
            arr[i0]+=i0+1-a; arr[i0+1:i1]+=1; arr[i1]+=e-i1
    ci=np.r_[0,np.cumsum(imm)]; cf=np.r_[0,np.cumsum(fun)]
    win=lambda c,m,a,b: c[min(max(m+b,0),N)]-c[min(max(m+a,0),N)]
    ivday0=(t.min().normalize()-t0).days
    for ts in t:
        m=int((ts-t0).total_seconds()//60); day=m//1440-ivday0; clock=m%1440
        # pseudo-prompts: same clock minute on each preintervention day
        pm=[d*1440+clock for d in range(0,ivday0)]
        pre_i=win(ci,m,-30,0); post_i=win(ci,m,0,30); pre_f=win(cf,m,-30,0); post_f=win(cf,m,0,30)
        cpre_i=np.mean([win(ci,x,-30,0) for x in pm]); cpost_i=np.mean([win(ci,x,0,30) for x in pm])
        cpre_f=np.mean([win(cf,x,-30,0) for x in pm]); cpost_f=np.mean([win(cf,x,0,30) for x in pm])
        in_imm=imm[max(m-1,0)]>0.5   # was in an immersive app in the minute before the prompt
        left5=in_imm and imm[m:m+5].sum()<2.5
        rows.append((pid,ts,day,clock//60,pre_i,post_i,pre_f,post_f,cpre_i,cpost_i,cpre_f,cpost_f,in_imm,left5))
E=pd.DataFrame(rows,columns=['id','ts','day','hour','pre_imm','post_imm','pre_fun','post_fun','c_pre_imm','c_post_imm','c_pre_fun','c_post_fun','in_imm','left5'])
E=E[(E.day>=0)&(E.day<=20)]; E['week']=E.day//7+1; E['type']=E.id.map(typ)
E['d_imm']=(E.post_imm-E.pre_imm)-(E.c_post_imm-E.c_pre_imm)   # prompt effect on immersive minutes (DiD vs same clock, baseline)
E['d_fun']=(E.post_fun-E.pre_fun)-(E.c_post_fun-E.c_pre_fun)
E.to_csv('prompt_events.csv',index=False); print('prompts',len(E),'per person median',E.groupby('id').size().median())
