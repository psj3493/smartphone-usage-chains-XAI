import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.size']=plt.rcParams['font.size']*1.3
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import os
exec('\n'.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'timeshapviz.py')).read().split('\n')[5:13]))  # shared settings
TY=['sustained','fading','nonresponder']
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')]); d['clock']=pd.to_datetime(d.hour).dt.hour
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
H=pd.read_parquet('gs_hourly_attr.parquet'); lags=list(range(-24,0))
P=pd.read_csv('person_period_group_phi.csv'); imm=P[P.group.isin(IMM)].groupby(['id','period']).phi_recent.sum().unstack()
chg=(imm['wk3']-imm['base']).dropna().rename('chg').to_frame(); chg['type']=chg.index.map(typ)
pick={}
for t,g in chg.groupby('type'):
    med=g.chg.median(); pid=(g.chg-med).abs().idxmin(); pick[t]=(pid,med,g.loc[pid,'chg']); print(t,'median %.2f'%med,'pick',pid,'%.2f'%g.loc[pid,'chg'])
Wr=H[(H.lag>=-4)&H.group.isin(IMM)].groupby('win').phi.sum().rename('rimm')
meta=d.groupby('win').agg(id=('id','first'),period=('period','first'),clock=('clock','first'),f=('f_full','first'),y=('y','first')).join(Wr).fillna({'rimm':0})
def choose(pid,per):
    m=meta[(meta.id==pid)&(meta.period==per)]; e=m[m.clock.between(20,23)]; m=e if len(e) else m
    return (m.rimm-m.rimm.median()).abs().idxmin()
sel={t:[choose(pick[t][0],'base'),choose(pick[t][0],'wk3')] for t in TY}
mats={}; vmax=0
for t in TY:
    for w in sel[t]:
        M=H[H.win==w].pivot_table(index='group',columns='lag',values='phi',aggfunc='sum').reindex(index=GN,columns=lags).fillna(0); mats[w]=M; vmax=max(vmax,np.abs(M.values).max())
fig,ax=plt.subplots(3,2,figsize=(13,7.8),sharex=True,sharey=True)
for i,t in enumerate(TY):
    for k,(w,lab) in enumerate(zip(sel[t],['Preintervention','Week 3'])):
        r=meta.loc[w]; a=ax[i,k]
        im=a.imshow(mats[w].values,aspect='auto',cmap=DIV,norm=TwoSlopeNorm(0,-vmax,vmax))
        a.set_yticks(range(len(GN))); a.set_yticklabels([GL[g] for g in GN]); a.set_xticks(range(0,24,4)); a.set_xticklabels(lags[::4]); a.grid(False)
        a.set_title(f'{TL[t].split(" (")[0]} · {lab} · {int(r.clock)}:00 (pred. {r.f:.0f} / obs. {r.y:.0f} min)',loc='left',fontsize=10.5,color=TC[t] if t!='nonresponder' else '#000000')
        if i==2: a.set_xlabel('Hours before predicted hour (lag)')
cb=fig.colorbar(im,ax=ax,fraction=.02,pad=.01); cb.set_label('Contribution (min/h)')
fig.savefig('fig/figA2_cases.png',dpi=300,bbox_inches='tight'); print(sel)
