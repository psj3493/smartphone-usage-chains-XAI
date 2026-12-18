"""Deletion faithfulness: mask players in order of |phi| (GS-SHAP) vs random order; track |f(x)-f(x_masked)|."""
import sys, numpy as np, pandas as pd, torch, json
sys.path.insert(0,'gsshap_repo')
from gsshap.models import build_sequence_model
torch.set_num_threads(1)
Z=np.load('windows_T24.npz',allow_pickle=True); X,y=Z['X'],Z['y']
G=json.load(open('hsic_groups_beh_K5.json'))['groups']; GN=['functional','sns','content','game','screen']; NB=45
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')])
models={}
for fi in range(5):
    c=torch.load(f'model_transformer_f{fi}.pt',weights_only=False); m=build_sequence_model('transformer',input_dim=49,hidden_dim=32,num_layers=1,output_dim=1,dropout=0.2,task='reg'); m.load_state_dict(c['state']); m.eval(); models[fi]=(m,c['mu'],c['sd'],set(c['te'].tolist()))
fold={i:f for f,(_,_,_,te) in models.items() for i in te}
rng=np.random.default_rng(1); wins=rng.choice(d.win.unique(),300,replace=False)
steps=np.linspace(0,1,11); curves={'gsshap':[],'random':[]}
for w in wins:
    m,mu,sd,_=models[fold[w]]; x=X[w].copy(); x[:,:NB]=np.nan_to_num((x[:,:NB]-mu)/sd,nan=0.0); x=x.astype(np.float32)
    P=d[d.win==w]; cells=[(r.t0,r.t1,G[GN.index(r.group)]) for r in P.itertuples()]; ncell=np.array([(t1-t0)*len(v) for t0,t1,v in cells]); tot=ncell.sum()
    f=lambda z: float(m(torch.from_numpy(z[None]))[0])*60
    f0=f(x)
    for name,order in [('gsshap',np.argsort(-P.phi.abs().values)),('random',rng.permutation(len(P)))]:
        cur=[]; xm=x.copy(); done=0; k=0
        for s in steps:
            while k<len(order) and done/tot < s-1e-9:
                t0,t1,v=cells[order[k]]; xm[t0:t1,v]=0.0; done+=ncell[order[k]]; k+=1
            cur.append(abs(f(xm)-f0))
        curves[name].append(cur)
for k,v in curves.items():
    v=np.array(v); auc=np.trapezoid(v.mean(0),steps); print(f'{k:7s} deletion AUC {auc:.2f} | curve {np.round(v.mean(0),2)}')
a=np.trapezoid(np.array(curves['gsshap']),steps,axis=1); b=np.trapezoid(np.array(curves['random']),steps,axis=1)
from scipy.stats import wilcoxon; print('paired Wilcoxon p',wilcoxon(a,b).pvalue,'| ratio',round(a.mean()/b.mean(),2))
