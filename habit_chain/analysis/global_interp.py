import numpy as np, pandas as pd, json
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')])
GN=['functional','sns','content','game','screen']
W=d.groupby(['win','group']).agg(phi=('phi','sum'),nseg=('segment','count'),id=('id','first'),period=('period','first'),hour=('hour','first')).reset_index()
W['abs']=W.phi.abs()
tot=W.groupby('win').abs.sum()
A=W.groupby('group').agg(mean_phi=('phi','mean'),mean_abs=('abs','mean'),pos_frac=('phi',lambda x:(x>0).mean()),multi_seg=('nseg',lambda x:(x>1).mean()))
A['abs_share']=A.mean_abs/A.mean_abs.sum()
print('[A] Global importance (minutes of next-hour use)'); print(A.loc[GN].round(3))
# per-person importance ranking stability
pp=W.groupby(['id','group']).abs.mean().unstack()[GN]; print('\nshare of people for whom group is top-1:',(pp.idxmax(1).value_counts(normalize=True)).round(2).to_dict())
# [B] lag profile: spread each player's phi uniformly over its hours; lag 1 = most recent hour
rows=[]
for r in d.itertuples():
    L=r.t1-r.t0
    for t in range(r.t0,r.t1): rows.append((r.win,r.group,24-t,r.phi/L))
C=pd.DataFrame(rows,columns=['win','group','lag','phi'])
B=C.groupby(['group','lag']).phi.mean().unstack()
B.to_csv('global_lag_profile.csv')
print('\n[B] Mean contribution per lag hour (minutes) - lags 1-6 and 7-24 summed')
print(pd.DataFrame({'lag1':B[1],'lag2_3':B[[2,3]].sum(1),'lag4_6':B[[4,5,6]].sum(1),'lag7_24':B[list(range(7,25))].sum(1)}).loc[GN].round(3))
# [C] by target clock hour
W['clock']=pd.to_datetime(W.hour).dt.hour
Ck=W.groupby(['group','clock']).phi.mean().unstack()
Ck.to_csv('global_clock_profile.csv')
blk={'night 0-5':range(0,6),'morning 6-11':range(6,12),'afternoon 12-17':range(12,18),'evening 18-23':range(18,24)}
print('\n[C] Mean contribution by target time of day'); print(pd.DataFrame({k:Ck[list(v)].mean(1) for k,v in blk.items()}).loc[GN].round(2))
# segmentation summary
segs=d.groupby(['win','group']).segment.count()
print('\nsegments per group-window: mean',segs.mean().round(2),'| windows with any split',(segs.groupby('win').max()>1).mean().round(2))
cp=d[d.t0>0].groupby('group').t0.apply(lambda x:(24-x).describe()[['count','50%']]).unstack(); print('change points (lag of boundary):'); print(cp)
