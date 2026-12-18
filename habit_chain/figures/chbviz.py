import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kruskal, mannwhitneyu
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13.8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#222222',
 'axes.labelcolor':'#000000','xtick.color':'#000000','ytick.color':'#000000','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6})
od=pd.read_csv('inputs/overdependence_levels.csv',encoding='utf-8-sig').set_index('id')
L=pd.read_csv('paperviz_long_tr.csv'); L=L[L.period=='base']
L['lvl']=L.id.map(od.level_label); L['sas']=L.id.map(od.sas_total); L=L.dropna(subset=['lvl'])
LC={'low':'#84b9f3','middle':'#257de0','high':'#0b3a7a'}
# ---- interaction dependence (Xie et al. Fig 7 style): recent-4h minutes vs contribution, coloured by overdependence level
rows=[('SNS chain, recent 4 h','SNS (recent 4 h)'),('Content chain, recent 4 h','Content (recent 4 h)'),('Game chain, recent 4 h','Game (recent 4 h)'),('Functional use, recent 4 h','Functional use (recent 4 h)')]
fig,ax=plt.subplots(1,4,figsize=(12,3.2)); res=[]
for k,(r,t) in enumerate(rows):
    S=L[L.row==r]
    for lv in ['low','middle','high']:
        s=S[S.lvl==lv]; ax[k].scatter(np.log1p(s.val),s.phi,s=3,color=LC[lv],alpha=.35,lw=0,label=lv.capitalize(),rasterized=True)
        # binned mean line
        b=pd.cut(np.log1p(s.val),bins=np.linspace(0,np.log1p(S.val.quantile(.99)),9)); m=s.groupby(b,observed=True).phi.mean()
        ax[k].plot([iv.mid for iv in m.index],m.values,color=LC[lv],lw=2)
    ax[k].axhline(0,color='#999999',lw=.7); ax[k].set_title(t,loc='left',fontsize=13.8); ax[k].set_xlabel('log(1 + minutes used)')
    lo,hi=S.phi.quantile([.01,.99]); ax[k].set_ylim(lo,hi)
    # person-level slope of contribution on log minutes; relation to overdependence
    sl=S.groupby('id').apply(lambda x: np.polyfit(np.log1p(x.val),x.phi,1)[0] if x.val.gt(0).sum()>=3 else np.nan).dropna()
    rho,p=spearmanr(sl,od.loc[sl.index,'sas_total']); kw=kruskal(*[sl[od.loc[sl.index,'level_label']==lv] for lv in ['low','middle','high']]).pvalue
    med={lv:sl[od.loc[sl.index,'level_label']==lv].median() for lv in ['low','middle','high']}
    res.append((t,len(sl),med['low'],med['middle'],med['high'],rho,p,kw))
ax[0].set_ylabel('Contribution to next-hour use (min)'); ax[0].legend(frameon=False,fontsize=10.9,title='Overdependence',title_fontsize=10.9,markerscale=3)
(lambda *a,**k: None)(.01,.005,'Preintervention windows. Points: windows; lines: binned means by overdependence level. y-axis clipped to 1st–99th percentile.',fontsize=10.2,color='#666666')
fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('fig/figT5_interaction_od.png',dpi=300,bbox_inches='tight'); plt.close()
R=pd.DataFrame(res,columns=['player','n','slope_low','slope_mid','slope_high','rho_SAS','p_rho','p_KW']); print(R.round(3).to_string(index=False)); R.to_csv('interaction_od.csv',index=False)
# ---- TimeSHAP pruning-style horizon: share of absolute contribution in the most recent k hours, by type and period
H=pd.read_parquet('gs_hourly_attr.parquet'); H['a']=H.phi.abs()
W=H.groupby(['id','type','period','win','lag']).a.sum().reset_index()
tot=W.groupby(['id','type','period','win']).a.transform('sum'); W['sh']=W.a/tot
cur=[]
for k in range(1,25):
    s=W[W.lag>=-k].groupby(['id','type','period','win']).sh.sum().groupby(['id','type','period']).mean().rename(k); cur.append(s)
C=pd.concat(cur,axis=1).reset_index()
TC={'sustained':'#257de0','fading':'#f47230','nonresponder':'#8c8c8c'}; TL={'sustained':'Sustained','fading':'Transient','nonresponder':'Non-responder'}
fig,ax=plt.subplots(1,2,figsize=(9,3.2),sharey=True)
for j,per in enumerate(['base','wk3']):
    for t in TC:
        m=C[(C.type==t)&(C.period==per)][list(range(1,25))]; ax[j].plot(range(1,25),m.mean(),color=TC[t],lw=2,label=TL[t])
    ax[j].plot([0,24],[0,1],color='#bbbbbb',ls=':',lw=1,label='Uniform'); ax[j].set_title({'base':'Preintervention','wk3':'Week 3'}[per],loc='left',fontsize=13.8)
    ax[j].set_xlabel('Most recent k hours included'); ax[j].set_xticks([1,4,8,12,16,20,24])
ax[0].set_ylabel('Share of total |contribution|'); ax[0].legend(frameon=False,fontsize=10.9)
(lambda *a,**k: None)(.01,.005,'cumulative share of absolute attribution from the most recent k hours (participant means).',fontsize=10.2,color='#666666')
fig.tight_layout(rect=(0,.04,1,1)); fig.savefig('fig/figT6_horizon.png',dpi=300,bbox_inches='tight'); plt.close()
for per in ['base','wk3']:
    for t in TC: x=C[(C.type==t)&(C.period==per)][4]; print(per,t,'rec4 share median %.3f'%x.median())
P=C.pivot_table(index=['id','type'],columns='period',values=4).reset_index(); P['d']=P.wk3-P.base
for a,b in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]: print('d rec4share',a,b,'%.3f'%mannwhitneyu(P[P.type==a].d.dropna(),P[P.type==b].d.dropna()).pvalue)
print(P.groupby('type').d.median().round(3))
b=C[C.period=='base']; print('base KW rec4share p=%.3f'%kruskal(*[b[b.type==t][4] for t in TC]).pvalue)
