import numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
Z=np.load('windows_T24.npz',allow_pickle=True); y=Z['y']
fig,axs=plt.subplots(1,2,figsize=(8,3.6))
for ax,b,lab in zip(axs,['transformer','bilstm'],['(a) Transformer','(b) BiLSTM']):
    p=np.zeros(len(y)); r2s=[]
    for fi in range(5):
        c=torch.load(f'model_{b}_f{fi}.pt',weights_only=False); p[c['te']]=c['pred']*60; t=y[c['te']]; r2s.append(1-((c['pred']*60-t)**2).sum()/((t-t.mean())**2).sum())
    hb=ax.hexbin(y,p,gridsize=40,bins='log',cmap='Blues',mincnt=1,extent=(0,60,-5,60)); ax.plot([0,60],[0,60],'--',color='#c92a2b',lw=1)
    mae=np.abs(p-y).mean(); rmse=np.sqrt(((p-y)**2).mean())
    ax.text(2,55,f'R² = {np.mean(r2s):.2f} (fold mean)\nMAE = {mae:.1f} min\nRMSE = {rmse:.1f} min',fontsize=8,va='top')
    ax.set_xlabel('Actual next-hour use (min)'); ax.set_ylabel('Predicted (min)'); ax.set_title(lab,loc='left',fontsize=9.5)
plt.colorbar(hb,ax=axs[1],label='windows (log)')
fig.text(0.01,-0.02,'Out-of-sample predictions from person-grouped 5-fold cross-validation (61,403 windows, 78 participants).',fontsize=7.5,color='#666666')
plt.tight_layout(); plt.savefig('fig/figD_actual_vs_pred.png',dpi=200,bbox_inches='tight'); print('ok')
