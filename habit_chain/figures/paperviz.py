"""Paper-style SHAP figures (summary beeswarm, dependence with threshold & interaction colour, heatmap with f(x),
actual-vs-predicted) adapted to GS-SHAP group-segment players. Players are summarised as group x {recent 4 h, earlier 20 h}."""
import sys, json, numpy as np, pandas as pd, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
src=sys.argv[1] if len(sys.argv)>1 else 'tr'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13.3,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#222222'})
FEATCM=LinearSegmentedColormap.from_list('fv',['#257de0','#8a3fb8','#ec4647'])          # low blue -> high red (paper convention)
DIV=LinearSegmentedColormap.from_list('dv',['#1757ac','#84b9f3','#efefef','#f5a3a3','#c92a2b'])
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')]) if src=='tr' else pd.read_csv('gs_bilstm.csv')
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
Z=np.load('windows_T24.npz',allow_pickle=True); X=Z['X']; F=list(Z['feats'])
GN=['functional','sns','content','game','screen']; GL={'functional':'Functional use','sns':'SNS chain','content':'Content chain','game':'Game chain','screen':'Screen checks'}
# feature value of each group in a span = minutes of its use channels (screen: screen sessions count)
USE={'functional':['use_MSG','use_INFO','use_LIFE'],'sns':['use_SNS'],'content':['use_CONTENT'],'game':['use_GAME'],'screen':['screen_sessions']}
def gval(w,g,a,b): return np.nansum(np.expm1(X[w,a:b][:,[F.index(c) for c in USE[g]]]))
R=20  # window index >= R -> recent 4 h
d['frac_recent']=(d.t1.clip(lower=R)-d.t0.clip(lower=R)).clip(lower=0)/(d.t1-d.t0)
rows=[]
for (w,g),s in d.groupby(['win','group']):
    pr=(s.phi*s.frac_recent).sum(); pe=s.phi.sum()-pr; r=s.iloc[0]
    rows.append((w,r.id,r.period,r.hour,g,'recent 4 h',pr,gval(w,g,R,24),r.f_full,r.y)); rows.append((w,r.id,r.period,r.hour,g,'earlier 20 h',pe,gval(w,g,0,R),r.f_full,r.y))
L=pd.DataFrame(rows,columns=['win','id','period','hour','group','span','phi','val','f','y']); L['type']=L.id.map(typ); L['clock']=pd.to_datetime(L.hour).dt.hour
L['row']=L.group.map(GL)+', '+L.span
L.to_csv(f'paperviz_long_{src}.csv',index=False)
def beeswarm(ax,S,title,order=None,xlim=None):
    imp=S.groupby('row').phi.apply(lambda x:x.abs().mean()).sort_values(ascending=False); order=order or list(imp.index)
    rng=np.random.default_rng(0)
    for k,r in enumerate(order):
        s=S[S.row==r]; v=s.phi.values; fv=s.val.values; q=np.nanpercentile(fv,[5,95]) if len(fv) else (0,1)
        c=np.clip((fv-q[0])/(q[1]-q[0]+1e-9),0,1)
        # vertical jitter scaled by local density (beeswarm-like)
        h,edges=np.histogram(v,bins=60); idx=np.clip(np.digitize(v,edges)-1,0,59); dens=h[idx]/h.max()
        yj=len(order)-1-k+(rng.uniform(-1,1,len(v))*0.38*dens)
        ax.scatter(v,yj,c=c,cmap=FEATCM,s=2.2,alpha=0.7,linewidths=0,rasterized=True)
    ax.axvline(0,color='#999999',lw=0.7); ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1]); ax.set_xlabel('SHAP value (min of next-hour use)')
    ax.set_title(title,loc='left',fontsize=13.3)
    if xlim: ax.set_xlim(*xlim)
    return order
# ---- Fig A: summary plots (global + per type)
fig=plt.figure(figsize=(15,9)); gsx=fig.add_gridspec(2,2,hspace=0.34,wspace=0.95)
order=beeswarm(fig.add_subplot(gsx[0,0]),L,'(a) All participants (n=78)',xlim=(-25,30))
for k,(t,lab) in enumerate([('sustained','(b) Sustained responders (n=12)'),('fading','(c) Transient responders (n=20)'),('nonresponder','(d) Non-responders (n=46)')]):
    beeswarm(fig.add_subplot(gsx[(k+1)//2,(k+1)%2]),L[L.type==t],lab,order=order,xlim=(-25,30))
cax=fig.add_axes([0.93,0.35,0.012,0.3]); cb=plt.colorbar(plt.cm.ScalarMappable(cmap=FEATCM),cax=cax,ticks=[0,1]); cb.ax.set_yticklabels(['Low','High']); cb.set_label('Group activity in span')
(lambda *a,**k: None)(0.01,0.01,'Each dot is one explained hour (window). Rows ordered by mean |SHAP| across all participants. Response types recomputed from app-log use.',fontsize=10.5,color='#666666')
plt.savefig(f'fig/figA_summary_{src}.png',dpi=300,bbox_inches='tight'); plt.close()
# ---- Fig B: dependence plots (recent 4 h): activity vs SHAP, zero-crossing threshold; interaction coloured by clock hour / period
from scipy.ndimage import uniform_filter1d
fig,axs=plt.subplots(2,5,figsize=(16,7))
for k,g in enumerate(GN):
    s=L[(L.group==g)&(L.span=='recent 4 h')].copy(); s=s[s.val<=np.nanpercentile(s.val,99)]
    for row,(col,cm,lab) in enumerate([('clock',plt.cm.twilight_shifted,'Clock hour'),('pcode',None,'Period')]):
        ax=axs[row,k]
        if col=='clock': sc=ax.scatter(s.val,s.phi,c=s.clock,cmap=cm,s=3,alpha=0.6,linewidths=0,rasterized=True,vmin=0,vmax=23)
        else:
            for per,c in zip(['base','wk1','wk2','wk3'],['#8c8c8c','#84b9f3','#257de0','#0f4a96']):
                q=s[s.period==per]; ax.scatter(q.val,q.phi,c=c,s=3,alpha=0.55,linewidths=0,rasterized=True,label={'base':'Pre','wk1':'Wk1','wk2':'Wk2','wk3':'Wk3'}[per])
        o=s.sort_values('val'); sm=uniform_filter1d(o.phi.values,size=max(25,len(o)//40)); ax.plot(o.val,sm,color='#191919',lw=1.2)
        cross=np.where(np.diff(np.sign(sm))>0)[0]
        if len(cross):
            th=o.val.values[cross[0]]; ax.axvline(th,color='#c92a2b',ls='--',lw=0.9); ax.text(th,ax.get_ylim()[1]*0.85,f' {th:.0f}',color='#c92a2b',fontsize=11.2)
        ax.axhline(0,color='#999999',lw=0.6,ls='--'); ax.set_xlabel(('Sessions' if g=='screen' else 'Minutes') + ' in last 4 h',fontsize=12)
        if k==0: ax.set_ylabel('SHAP value (min)')
        ax.set_title(f'({"abcdefghij"[row*5+k]}) {GL[g]}',loc='left',fontsize=12.6)
    if k==4:
        plt.colorbar(sc,ax=axs[0,4],label='Clock hour'); axs[1,4].legend(frameon=False,fontsize=10.5,markerscale=4,title='Period',title_fontsize=10.5,loc='upper right',bbox_to_anchor=(1.55,1.0))
(lambda *a,**k: None)(0.01,-0.01,'Recent-4-h players. Black line: moving average; red dashed line: activity level where the average contribution turns positive. Top row coloured by time of day, bottom row by intervention period.',fontsize=10.5,color='#666666')
plt.tight_layout(); plt.savefig(f'fig/figB_dependence_{src}.png',dpi=300,bbox_inches='tight'); plt.close()
# ---- Fig C: heatmap plots per type (windows sorted by f(x)), rows = 5 groups (both spans summed)
G5=L.groupby(['win','group','type']).agg(phi=('phi','sum'),f=('f','first')).reset_index()
fig=plt.figure(figsize=(11,8)); vmax=np.nanpercentile(np.abs(G5.phi),98)
for k,(t,lab) in enumerate([('sustained','(a) Sustained'),('fading','(b) Transient'),('nonresponder','(c) Non-responder')]):
    M=G5[G5.type==t].pivot(index='win',columns='group',values='phi')[GN]; f=G5[G5.type==t].groupby('win').f.first().loc[M.index]
    o=np.argsort(-f.values); M=M.iloc[o]; f=f.iloc[o]
    top=fig.add_axes([0.08,0.70-k*0.31+0.225,0.72,0.04]); top.plot(f.values,color='#191919',lw=1); top.set_xlim(-0.5,len(f)-0.5); top.axis('off'); top.text(-0.01,0.5,'f(x)',transform=top.transAxes,ha='right',va='center')
    ax=fig.add_axes([0.08,0.70-k*0.31,0.72,0.20]); im=ax.imshow(M.T.values,aspect='auto',cmap=DIV,norm=TwoSlopeNorm(0,-vmax,vmax),interpolation='nearest')
    ax.set_yticks(range(5)); ax.set_yticklabels([GL[g] for g in GN]); ax.set_xlabel('Explained hours (sorted by predicted next-hour use)'); ax.set_title(lab+f'  (n windows={len(M)})',loc='left',fontsize=13.3)
    bar=fig.add_axes([0.81,0.70-k*0.31,0.06,0.20]); bar.barh(range(5),np.abs(M).mean().values,color='#191919',height=0.6); bar.set_ylim(4.5,-0.5); bar.set_yticks([]); bar.spines[['left','top','right']].set_visible(False); bar.set_xlabel('mean |φ|',fontsize=10.5)
cax=fig.add_axes([0.92,0.25,0.012,0.5]); plt.colorbar(im,cax=cax,label='SHAP value (min)')
plt.savefig(f'fig/figC_heatmap_{src}.png',dpi=300,bbox_inches='tight'); plt.close()
print('figs done',src)
