import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#222222','axes.labelcolor':'#000000','xtick.color':'#000000','ytick.color':'#000000','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6})
CAT=['#257de0','#f47230','#00b894','#f2a600','#ee7fac']
GN=['functional','sns','content','game','screen']; GL={'functional':'Functional (MSG/INFO/LIFE)','sns':'SNS chain','content':'Content chain','game':'Game chain','screen':'Screen checks'}
TY=['sustained','fading','nonresponder']; TC={'sustained':CAT[0],'fading':CAT[1],'nonresponder':'#8c8c8c'}; TL={'sustained':'Sustained (n=12)','fading':'Transient (n=20)','nonresponder':'Non-responder (n=46)'}
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')]); typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
W=d.groupby(['id','period','win','group']).agg(phi=('phi','sum'),hour=('hour','first')).reset_index(); W['abs']=W.phi.abs(); W['clock']=pd.to_datetime(W.hour).dt.hour
# Fig 1: global
fig,ax=plt.subplots(1,2,figsize=(9,3.4),gridspec_kw={'width_ratios':[1,1.5]})
imp=W.groupby('group')['abs'].mean().loc[GN]; share=imp/imp.sum()*100
ax[0].barh([GL[g] for g in GN][::-1],share.values[::-1],color=CAT[0],height=0.6)
for i,v in enumerate(share.values[::-1]): ax[0].text(v+1,i,f'{v:.0f}%',va='center',color='#191919')
ax[0].set_xlabel('Share of mean |SHAP| (%)'); ax[0].set_xlim(0,60); ax[0].grid(axis='y',visible=False); ax[0].set_title('A. Global importance of group players',loc='left',fontsize=12.8)
ck=W.groupby(['group','clock']).phi.mean().unstack()
for k,g in enumerate(['sns','content','game','screen']):
    ax[1].plot(ck.columns,ck.loc[g],color=CAT[k+1],lw=2,label=GL[g])
ax[1].axhline(0,color='#999999',lw=0.8); ax[1].set_xticks(range(0,24,3)); ax[1].set_xlabel('Clock hour of predicted use'); ax[1].set_ylabel('Mean contribution (min)')
ax[1].set_title('B. Contribution by time of day',loc='left',fontsize=12.8); ax[1].legend(frameon=False,fontsize=10.8,loc='upper left')
(lambda *a,**k: None)(0.01,0.01,'Transformer next-hour model; functional group omitted from B (larger scale). ' 'Out-of-sample GS-SHAP, 6,240 windows from 78 participants.',fontsize=10.1,color='#666666')
plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig('fig/fig1_global.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 2: change in contribution by type
P=W.groupby(['id','period','group']).phi.mean().unstack('group'); P=P.reset_index(); P['type']=P.id.map(typ)
fig,ax=plt.subplots(1,3,figsize=(9,3.1),sharey=True)
for k,g in enumerate(['content','game','sns']):
    w=P.pivot(index='id',columns='period',values=g); ch=w.sub(w['base'],axis=0)
    for t in TY:
        m=ch[typ.loc[ch.index]==t]; mu=m[['base','wk1','wk2','wk3']].mean(); se=m[['base','wk1','wk2','wk3']].std()/np.sqrt(len(m))
        ax[k].errorbar(range(4),mu,yerr=se,color=TC[t],lw=2,marker='o',ms=5,capsize=2,label=TL[t])
    ax[k].axhline(0,color='#999999',lw=0.8); ax[k].set_xticks(range(4)); ax[k].set_xticklabels(['Pre','Wk1','Wk2','Wk3']); ax[k].set_title(GL[g],loc='left',fontsize=12.8)
ax[0].set_ylabel('Change in contribution vs pre (min)'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=10.8,ncol=3,loc='upper center')
(lambda *a,**k: None)(0.01,0.01,'Mean ± SE across participants. Response types recomputed from app-log use (to be replaced by the rebound-paper labels).',fontsize=10.1,color='#666666')
plt.tight_layout(rect=(0,0.06,1,0.9)); plt.savefig('fig/fig2_change_by_type.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 3: behaviour indicators
I=pd.read_csv('behav_indicators.csv'); I['type']=I.id.map(typ)
fig,ax=plt.subplots(1,3,figsize=(9,3.1))
for k,(c,lab) in enumerate([('immersive_chain_per_h','Immersive-chain transitions\nper hour of use'),('min_per_app_session','Minutes per app session'),('sns_share','SNS share of use')]):
    for t in TY:
        m=I[I.type==t].groupby('period')[c]; mu=m.mean().reindex(['base','wk1','wk2','wk3']); se=(m.std()/np.sqrt(m.count())).reindex(mu.index)
        ax[k].errorbar(range(4),mu,yerr=se,color=TC[t],lw=2,marker='o',ms=5,capsize=2,label=TL[t])
    ax[k].set_xticks(range(4)); ax[k].set_xticklabels(['Pre','Wk1','Wk2','Wk3']); ax[k].set_title(lab,loc='left',fontsize=12.2)
h,l=ax[2].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=10.8,ncol=3,loc='upper center')
(lambda *a,**k: None)(0.01,0.01,'Mean ± SE across participants; valid days only. Immersive chain = transitions among SNS, content and game apps.',fontsize=10.1,color='#666666')
plt.tight_layout(rect=(0,0.06,1,0.88)); plt.savefig('fig/fig3_behaviour.png',dpi=300,bbox_inches='tight'); plt.close()
print('ok')
