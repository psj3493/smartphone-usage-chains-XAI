"""Person-grouped 5-fold training of repo backbones for next-hour use prediction."""
import sys, time, argparse, numpy as np, torch
sys.path.insert(0,'gsshap_repo')
from gsshap.models import build_sequence_model, BiLSTMSeqModel
from sklearn.model_selection import GroupKFold
torch.set_num_threads(2)
p=argparse.ArgumentParser(); p.add_argument('--backbone',default='bilstm'); p.add_argument('--epochs',type=int,default=8)
p.add_argument('--folds',default='0,1,2,3,4'); p.add_argument('--hidden',type=int,default=32); a=p.parse_args()
Z=np.load('windows_T24.npz',allow_pickle=True); X,y,g=Z['X'],Z['y']/60.0,Z['id']
NB=45  # behavioural channels (log1p scaled); last 4 are context
folds=list(GroupKFold(5).split(X,y,g))
import inspect; print(inspect.signature(build_sequence_model))
def scale(Xtr,Xte):
    mu=np.nanmean(Xtr[:,:,:NB],axis=(0,1)); sd=np.nanstd(Xtr[:,:,:NB],axis=(0,1))+1e-6
    def f(X):
        X=X.copy(); X[:,:,:NB]=np.nan_to_num((X[:,:,:NB]-mu)/sd,nan=0.0); return X.astype(np.float32)
    return f(Xtr),f(Xte),mu,sd
for fi in map(int,a.folds.split(',')):
    tr,te=folds[fi]; t0=time.time()
    Xtr,Xte,mu,sd=scale(X[tr],X[te])
    torch.manual_seed(fi)
    m=build_sequence_model(a.backbone,input_dim=X.shape[2],hidden_dim=a.hidden,num_layers=1,output_dim=1,dropout=0.2,task='reg') if a.backbone!='bilstm' else BiLSTMSeqModel(X.shape[2],a.hidden,1,1,dropout=0.2,task='reg')
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    Xt=torch.from_numpy(Xtr); yt=torch.from_numpy(y[tr].astype(np.float32))
    for ep in range(a.epochs):
        m.train(); perm=torch.randperm(len(yt)); tot=0
        for b in range(0,len(yt),256):
            ix=perm[b:b+256]; opt.zero_grad(); l=((m(Xt[ix])-yt[ix])**2).mean(); l.backward(); opt.step(); tot+=l.item()*len(ix)
    m.eval()
    with torch.no_grad(): pr=torch.cat([m(torch.from_numpy(Xte[b:b+2048])) for b in range(0,len(te),2048)]).numpy()
    yy=y[te]; r2=1-((pr-yy)**2).sum()/((yy-yy.mean())**2).sum()
    print(f'{a.backbone} fold{fi} R2 {r2:+.3f} RMSE(min) {np.sqrt(((pr-yy)**2).mean())*60:.2f} train_mse {tot/len(yt):.4f} {time.time()-t0:.0f}s',flush=True)
    torch.save({'state':m.state_dict(),'mu':mu,'sd':sd,'te':te,'pred':pr,'backbone':a.backbone,'hidden':a.hidden,'D':X.shape[2]},f'model_{a.backbone}_f{fi}.pt')
