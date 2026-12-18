"""Nested hyperparameter search: within each outer training set, 20% of participants form an inner validation set.
Grid: hidden {16,32,64} x layers {1,2}, dropout 0.2; lr 1e-3; early stopping on inner validation MSE (max 20 epochs, patience 3).
Selected config retrained on the full outer training set for the selected epoch count, evaluated on the outer test fold."""
import sys, time, json, itertools, argparse, numpy as np, torch
sys.path.insert(0,'gsshap_repo')
from gsshap.models import build_sequence_model
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
torch.set_num_threads(2)
p=argparse.ArgumentParser(); p.add_argument('--backbone',default='transformer'); p.add_argument('--folds',default='0,1,2,3,4'); a=p.parse_args()
Z=np.load('windows_T24.npz',allow_pickle=True); X,y,g=Z['X'],(Z['y']/60.0).astype(np.float32),Z['id']; NB=45
folds=list(GroupKFold(5).split(X,y,g))
def scaler(Xfit):
    mu=np.nanmean(Xfit[:,:,:NB],axis=(0,1)); sd=np.nanstd(Xfit[:,:,:NB],axis=(0,1))+1e-6
    def f(X):
        X=X.copy(); X[:,:,:NB]=np.nan_to_num((X[:,:,:NB]-mu)/sd,nan=0.0); return torch.from_numpy(X.astype(np.float32))
    return f
def build(h,L,d): return build_sequence_model(a.backbone,input_dim=49,hidden_dim=h,num_layers=L,output_dim=1,dropout=d,task='reg')
def mse(m,Xv,yv):
    m.eval()
    with torch.no_grad(): pr=torch.cat([m(Xv[b:b+4096]) for b in range(0,len(yv),4096)])
    return float(((pr-yv)**2).mean()), pr.numpy()
def fit(m,Xt,yt,epochs,Xv=None,yv=None,pat=3,seed=0):
    torch.manual_seed(seed); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4); best=(1e9,0); hist=[]
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(yt))
        for b in range(0,len(yt),256):
            ix=perm[b:b+256]; opt.zero_grad(); ((m(Xt[ix])-yt[ix])**2).mean().backward(); opt.step()
        if Xv is not None:
            v,_=mse(m,Xv,yv); hist.append(v)
            if v<best[0]: best=(v,ep+1)
            elif ep+1-best[1]>=pat: break
    return best,hist
grid=list(itertools.product([16,32,64],[1,2],[0.2]))
res={}
for fi in map(int,a.folds.split(',')):
    tr,te=folds[fi]; t0=time.time()
    itr,iva=next(GroupShuffleSplit(1,test_size=0.2,random_state=fi).split(tr,groups=g[tr])); itr,iva=tr[itr],tr[iva]
    f=scaler(X[itr]); Xi,Xv=f(X[itr]),f(X[iva]); yi,yv=torch.from_numpy(y[itr]),torch.from_numpy(y[iva])
    scores=[]
    for (h,L,d) in grid:
        torch.manual_seed(fi); m=build(h,L,d); (v,ep),_=fit(m,Xi,yi,20,Xv,yv,seed=fi)
        scores.append(dict(hidden=h,layers=L,dropout=d,val_mse=v,epochs=ep)); print(fi,h,L,d,round(v,5),ep,f'{time.time()-t0:.0f}s',flush=True)
    best=min(scores,key=lambda s:s['val_mse'])
    f=scaler(X[tr]); Xt,Xte=f(X[tr]),f(X[te]); yt=torch.from_numpy(y[tr])
    torch.manual_seed(fi); m=build(best['hidden'],best['layers'],best['dropout']); fit(m,Xt,yt,best['epochs'],seed=fi)
    _,pr=mse(m,Xte,torch.from_numpy(y[te])); yy=y[te]; r2=1-((pr-yy)**2).sum()/((yy-yy.mean())**2).sum()
    out=dict(best=best,grid=scores,test_r2=float(r2),mae=float(np.abs(pr-yy).mean()*60),rmse=float(np.sqrt(((pr-yy)**2).mean())*60))
    res[fi]=out; print('FOLD',fi,'best',best,'R2 %.3f MAE %.2f RMSE %.2f'%(r2,out['mae'],out['rmse']),f'{time.time()-t0:.0f}s',flush=True)
    torch.save({'state':m.state_dict(),'cfg':best,'te':te,'pred':pr},f'tuned_{a.backbone}_f{fi}.pt')
    json.dump(res,open(f'tune_{a.backbone}_{a.folds.replace(",","")}.json','w'),indent=1)
