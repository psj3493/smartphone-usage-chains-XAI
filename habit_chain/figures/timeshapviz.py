"""TimeSHAP-style views of GS-SHAP output: global event(lag)-level strip+mean, global feature-level strip+mean,
lag profiles by response type x period, and local cell-level (group x lag) heatmaps.
Per-hour attribution = segment phi spread evenly over the hours of its segment (approximation for display)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13.8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#222222',
    'axes.labelcolor':'#000000','xtick.color':'#000000','ytick.color':'#000000','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6})
PT='#2a9d8f'; MU='#d1495b'
CAT=['#257de0','#f47230']; TC={'sustained':CAT[0],'fading':CAT[1],'nonresponder':'#8c8c8c'}
TL={'sustained':'Sustained (n=12)','fading':'Transient (n=20)','nonresponder':'Non-responder (n=46)'}
GN=['functional','sns','content','game','screen']; GL={'functional':'Functional use','sns':'SNS','content':'Content','game':'Game','screen':'Screen checks'}
IMM=['sns','content','game']
DIV=LinearSegmentedColormap.from_list('dv',['#1757ac','#84b9f3','#f4f4f4','#f5a3a3','#c92a2b'])
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')])
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
# expand to window x group x hour
rows=[]
for r in d.itertuples(index=False):
    v=r.phi/(r.t1-r.t0)
    for t in range(r.t0,r.t1): rows.append((r.win,r.id,r.period,r.hour,r.group,t-24,v))
H=pd.DataFrame(rows,columns=['win','id','period','hour','group','lag','phi']); H['type']=H.id.map(typ)
H.to_parquet('gs_hourly_attr.parquet')
lags=list(range(-24,0))
rng=np.random.default_rng(1)
def strip(ax,vals_by_x,xs,horizontal=False,n=250):
    for k,x in enumerate(xs):
        v=vals_by_x[k]; s=v if len(v)<=n else rng.choice(v,n,replace=False); j=rng.uniform(-.28,.28,len(s))
        if horizontal: ax.scatter(s,k+j,s=3,color=PT,alpha=.35,lw=0,rasterized=True)
        else: ax.scatter(x+j,s,s=3,color=PT,alpha=.35,lw=0,rasterized=True)
    m=[np.mean(v) for v in vals_by_x]
    if horizontal: ax.scatter(m,range(len(xs)),s=22,color=MU,zorder=3,label='Mean')
    else: ax.plot(xs,m,color=MU,lw=1.2,zorder=3); ax.scatter(xs,m,s=16,color=MU,zorder=3,label='Mean')
# ---- T1: global event(lag)-level, immersive vs functional vs screen
W=H.groupby(['win','lag','group']).phi.sum().unstack('group').fillna(0)
W['immersive']=W[IMM].sum(1)
fig,ax=plt.subplots(1,3,figsize=(11.5,3.4),sharex=True)
for k,(c,t) in enumerate([('immersive','Immersive use'),('functional','Functional use'),('screen','Screen checks')]):
    vb=[W.xs(l,level='lag')[c].values for l in lags]; strip(ax[k],vb,lags)
    lo,hi=np.percentile(np.concatenate(vb),[1,99]); ax[k].set_ylim(lo,hi)
    ax[k].axhline(0,color='#999999',lw=.7); ax[k].set_title(t,loc='left',fontsize=13.8); ax[k].set_xticks([-24,-20,-16,-12,-8,-4,-1])
    ax[k].set_xlabel('Hours before predicted hour (lag)')
ax[0].set_ylabel('Contribution per hour (min)')
ax[0].scatter([],[],s=6,color=PT,label='Window'); ax[0].legend(frameon=False,loc='upper left',fontsize=10.9)
(lambda *a,**k: None)(.01,.005,'Each point is one window (random 250 per lag shown); red = mean over 6,240 windows. '
         'Segment contributions spread evenly across the hours of each segment; y-axis clipped to 1st–99th percentile.',fontsize=10.2,color='#666666')
fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('fig/figT1_lag_global.png',dpi=300,bbox_inches='tight'); plt.close()
# ---- T2: global feature-level strip+mean (TimeSHAP fig 4 style), window-level group totals
G=H.groupby(['win','group']).phi.sum().unstack()
order=G.abs().mean().sort_values().index.tolist()
fig,ax=plt.subplots(figsize=(5.6,3.0))
strip(ax,[G[g].values for g in order],order,horizontal=True)
ax.set_yticks(range(len(order))); ax.set_yticklabels([GL[g] for g in order]); ax.axvline(0,color='#999999',lw=.7)
lo,hi=np.percentile(G.values,[1,99]); ax.set_xlim(lo,hi); ax.set_xlabel('Contribution to next-hour use (min)')
ax.scatter([],[],s=6,color=PT,label='Window'); ax.legend(frameon=False,loc='lower right',fontsize=10.9)
(lambda *a,**k: None)(.01,.01,'250 random windows per group shown, mean over all 6,240.',fontsize=10.2,color='#666666')
fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('fig/figT2_feature_global.png',dpi=300,bbox_inches='tight'); plt.close()
# ---- T3: immersive lag profile by type, pre vs week 3 (participant means)
P=H[H.group.isin(IMM)].groupby(['id','type','period','win','lag']).phi.sum().groupby(['id','type','period','lag']).mean().reset_index()
fig,ax=plt.subplots(1,3,figsize=(11.5,3.2),sharey=True)
for k,t in enumerate(['sustained','fading','nonresponder']):
    for per,ls,lab in [('base','-','Preintervention'),('wk3','--','Week 3')]:
        s=P[(P.type==t)&(P.period==per)].groupby('lag').phi; mu=s.mean(); se=s.sem()
        ax[k].plot(mu.index,mu.values,color=TC[t],ls=ls,lw=1.8,label=lab); ax[k].fill_between(mu.index,mu-se,mu+se,color=TC[t],alpha=.12,lw=0)
    ax[k].axhline(0,color='#999999',lw=.7); ax[k].set_title(TL[t],loc='left',fontsize=13.8); ax[k].set_xticks([-24,-20,-16,-12,-8,-4,-1]); ax[k].set_xlabel('Hours before predicted hour (lag)')
    ax[k].legend(frameon=False,fontsize=10.9,loc='upper left')
ax[0].set_ylabel('Immersive contribution per hour (min)')
(lambda *a,**k: None)(.01,.005,'Mean ± SE across participants of per-hour immersive contribution. Response types recomputed from app-log use.',fontsize=10.2,color='#666666')
fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('fig/figT3_lag_by_type.png',dpi=300,bbox_inches='tight'); plt.close()
# stats for text: share of immersive contribution in last 4 h and in last 1 h, by type x period
P['recent']=P.lag>=-4
S=P.groupby(['id','type','period']).apply(lambda x: pd.Series({'tot':x.phi.sum(),'rec4':x[x.recent].phi.sum(),'lag1':x[x.lag==-1].phi.sum()})).reset_index()
print(S.groupby(['type','period'])[['tot','rec4','lag1']].median().round(2).unstack('period'))
# ---- T4: local cell-level heatmaps: one sustained participant, evening window, pre vs week 3
d['clock']=pd.to_datetime(d.hour).dt.hour
cand=d[(d.id.map(typ)=='sustained')&(d.clock.between(20,23))].groupby(['id','period','win']).agg(f=('f_full','first'),y=('y','first')).reset_index()
best=None
for pid,s in cand.groupby('id'):
    b=s[s.period=='base'].sort_values('f',ascending=False); w3=s[s.period=='wk3'].sort_values('f')
    if len(b) and len(w3):
        gap=b.f.iloc[0]-w3.f.iloc[0]
        if best is None or gap>best[0]: best=(gap,pid,b.win.iloc[0],w3.win.iloc[0])
_,pid,wb,w3=best
fig,ax=plt.subplots(1,2,figsize=(11,2.9),sharey=True)
vmax=0
mats=[]
for w in [wb,w3]:
    M=H[H.win==w].pivot_table(index='group',columns='lag',values='phi',aggfunc='sum').reindex(index=GN,columns=lags).fillna(0); mats.append(M); vmax=max(vmax,np.abs(M.values).max())
for k,(w,M,lab) in enumerate(zip([wb,w3],mats,['Preintervention','Week 3'])):
    r=d[d.win==w].iloc[0]
    im=ax[k].imshow(M.values,aspect='auto',cmap=DIV,norm=TwoSlopeNorm(0,-vmax,vmax))
    ax[k].set_yticks(range(len(GN))); ax[k].set_yticklabels([GL[g] for g in GN]); ax[k].set_xticks(range(0,24,4)); ax[k].set_xticklabels(lags[::4])
    ax[k].grid(False); ax[k].set_xlabel('Hours before predicted hour (lag)')
    ax[k].set_title(f'{lab} · {int(r.clock)}:00 · predicted {r.f_full:.0f} min, actual {r.y:.0f} min',loc='left',fontsize=13.0)
cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.01); cb.set_label('Contribution (min/h)')
(lambda *a,**k: None)(.01,-.08,f'Cell-level view for one sustained participant (anonymised), evening windows. Red raises, blue lowers the prediction.',fontsize=10.2,color='#666666')
fig.savefig('fig/figT4_cell_local.png',dpi=300,bbox_inches='tight'); plt.close()
print('case',pid,wb,w3)
