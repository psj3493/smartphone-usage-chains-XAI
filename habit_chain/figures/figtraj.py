import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.size']=plt.rcParams['font.size']*1.25
import os
exec('\n'.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs.py')).read().split('\n')[:5]))  # shared colours and labels
T=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig')
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig',usecols=['id','day','use_total','observed'])
D=H.groupby(['id','day']).agg(u=('use_total','sum'),cov=('observed','mean')).reset_index(); D=D[D['cov']>=.9].merge(T,on='id')
base=D[D.day<0].groupby('id').u.mean().rename('b'); D=D.merge(base,on='id'); D['pct']=(D.u/D.b-1)*100
fig,ax=plt.subplots(figsize=(7.2,3.6),dpi=300)
ax.axvspan(-0.5,6.5,color='#eef3fb',zorder=0); ax.axvspan(13.5,20.5,color='#eef3fb',zorder=0); ax.axvline(-0.5,color='#666666',lw=.8,ls='--'); ax.axhline(0,color='#999999',lw=.8)
for t in TY:
    g=D[D.type==t].groupby('day').pct; m=g.mean(); se=g.sem()
    m7=pd.concat([m[m.index<0].rolling(3,center=True,min_periods=1).mean(),m[m.index>=0].rolling(3,center=True,min_periods=1).mean()])
    ax.plot(m.index,m7,color=TC[t],lw=2,label=TL[t],zorder=3); ax.fill_between(m.index,m7-se,m7+se,color=TC[t],alpha=.15,lw=0)
ax.set_xlim(-14,20); ax.set_xticks([-14,-7,0,7,14,20]); ax.set_xlabel('Day relative to intervention onset'); ax.set_ylabel('Change in daily use (%)')
ax.text(-7.5,ax.get_ylim()[1]*0.92,'Preintervention',ha='center',fontsize=11.2,color='#000000'); ax.text(3,ax.get_ylim()[1]*0.92,'Days 0–6',ha='center',fontsize=11.2,color='#000000'); ax.text(17,ax.get_ylim()[1]*0.92,'Days 14–20',ha='center',fontsize=11.2,color='#000000')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(axis='y',color='#e6e6e6',lw=.6); ax.legend(frameon=False,fontsize=10.0,loc='lower left')
plt.tight_layout(); plt.savefig('fig/fig_traj_by_type.png',bbox_inches='tight'); print(D.groupby(['type']).apply(lambda x: x[x.day>=0].groupby(pd.cut(x[x.day>=0].day,[-1,6,13,20])).pct.mean().round(1).tolist()))
