import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0,'gsshap_repo'); 
from gsshap.models import BiLSTMSeqModel
from data import load, FEATS
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr
torch.set_num_threads(2)
ids,seq,prof,y,S,P=load('base')
class StaticBiLSTM(nn.Module):
    """Repo BiLSTM encoder + static covariates concatenated before the head."""
    def __init__(s,D,ds,h=32,drop=0.3):
        super().__init__(); s.lstm=nn.LSTM(D,h,batch_first=True,bidirectional=True)
        s.fc=nn.Sequential(nn.Linear(2*h+ds,h),nn.ReLU(),nn.Dropout(drop),nn.Linear(h,1))
    def forward(s,x,st):
        o,_=s.lstm(x); return s.fc(torch.cat([o[:,-1,:],st],1)).squeeze(-1)
def fit_nn(Xtr,Str,ytr,Xte,Ste,seed,epochs=80):
    torch.manual_seed(seed); m=StaticBiLSTM(Xtr.shape[2],Str.shape[1])
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-2)
    Xt,St,yt=map(lambda a:torch.tensor(a,dtype=torch.float32),(Xtr,Str,ytr))
    g=torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(yt),generator=g)
        for b in range(0,len(yt),16):
            ix=perm[b:b+16]; opt.zero_grad(); l=((m(Xt[ix],St[ix])-yt[ix])**2).mean(); l.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return m(torch.tensor(Xte,dtype=torch.float32),torch.tensor(Ste,dtype=torch.float32)).numpy(), m
def prep(Xtr,Xte):
    mu=np.nanmean(Xtr,axis=(0,1)); sd=np.nanstd(Xtr,axis=(0,1))+1e-6
    f=lambda X: np.nan_to_num((X-mu)/sd,nan=0.0)
    return f(Xtr),f(Xte)
res={k:[] for k in ['mean','ridge_age_sex_use','ridge_all_agg','bilstm_24h','bilstm_336h']}
tot_use=np.nanmean(np.expm1(seq[:,:,:6]).sum(2),1)[:,None]
agg=np.nanmean(seq,1)
for rep in range(5):
    kf=KFold(5,shuffle=True,random_state=rep); pred={k:np.zeros(len(y)) for k in res}
    for tr,te in kf.split(y):
        ym,ys=y[tr].mean(),y[tr].std(); z=(y-ym)/ys
        Sm,Ss=S[tr].mean(0),S[tr].std(0)+1e-6; Sz=(S-Sm)/Ss
        pred['mean'][te]=ym
        A=np.c_[Sz,np.log(tot_use)]; r=RidgeCV(alphas=np.logspace(-2,3,20)).fit(A[tr],z[tr]); pred['ridge_age_sex_use'][te]=r.predict(A[te])*ys+ym
        am,asd=agg[tr].mean(0),agg[tr].std(0)+1e-6; B=np.c_[Sz,(agg-am)/asd]; r=RidgeCV(alphas=np.logspace(-1,4,20)).fit(B[tr],z[tr]); pred['ridge_all_agg'][te]=r.predict(B[te])*ys+ym
        for name,X in [('bilstm_24h',prof),('bilstm_336h',seq)]:
            a,b=prep(X[tr],X[te]); p,_=fit_nn(a,Sz[tr],z[tr],b,Sz[te],seed=rep*10)
            pred[name][te]=p*ys+ym
    for k in res:
        e=pred[k]-y; res[k].append((np.sqrt((e**2).mean()),np.abs(e).mean(),1-(e**2).sum()/((y-y.mean())**2).sum(),spearmanr(pred[k],y).statistic if k!='mean' else 0))
    print('rep',rep,'done',flush=True)
print(f"{'model':22s} RMSE    MAE    R2_oos  rho")
for k,v in res.items():
    v=np.array(v); print(f"{k:22s} {v[:,0].mean():6.2f} {v[:,1].mean():6.2f} {v[:,2].mean():+.3f} {v[:,3].mean():+.3f}  (R2 sd {v[:,2].std():.3f})")
