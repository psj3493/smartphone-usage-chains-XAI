import sys, numpy as np, torch, torch.nn as nn

from data import load
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
ids,sb,pb,y,S,P=load('base'); _,si,pi,_,_,_=load('int')
class Enc(nn.Module):
    def __init__(s,D,h=32):
        super().__init__(); s.lstm=nn.LSTM(D,h,batch_first=True,bidirectional=True); s.fc=nn.Sequential(nn.Linear(2*h,h),nn.ReLU(),nn.Dropout(.3),nn.Linear(h,1))
    def forward(s,x): o,_=s.lstm(x); return s.fc(o[:,-1,:]).squeeze(-1)
def prep(Xtr,Xte):
    mu=np.nanmean(Xtr,axis=(0,1)); sd=np.nanstd(Xtr,axis=(0,1))+1e-6
    f=lambda X: np.nan_to_num((X-mu)/sd,nan=0.0); return f(Xtr),f(Xte)
def run(B,I,name):
    aucs=[];aucl=[]
    for rep in range(3):
        kf=KFold(5,shuffle=True,random_state=rep); pn=np.zeros(2*len(ids)); pl=np.zeros(2*len(ids))
        X=np.concatenate([B,I]); lab=np.r_[np.zeros(len(ids)),np.ones(len(ids))]
        for tr,te in kf.split(ids):
            TR=np.r_[tr,tr+len(ids)]; TE=np.r_[te,te+len(ids)]   # both periods of a person in same fold
            a,b=prep(X[TR],X[TE])
            torch.manual_seed(rep); m=Enc(X.shape[2]); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2)
            Xt=torch.tensor(a,dtype=torch.float32); yt=torch.tensor(lab[TR],dtype=torch.float32)
            for ep in range(60):
                m.train(); perm=torch.randperm(len(yt))
                for k in range(0,len(yt),16):
                    ix=perm[k:k+16]; opt.zero_grad(); l=nn.functional.binary_cross_entropy_with_logits(m(Xt[ix]),yt[ix]); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): pn[TE]=m(torch.tensor(b,dtype=torch.float32)).numpy()
            agg=lambda Z: np.nanmean(Z,1); A=agg(X); am,asd=np.nanmean(A[TR],0),np.nanstd(A[TR],0)+1e-6
            lr=LogisticRegressionCV(Cs=10,max_iter=2000).fit(np.nan_to_num((A[TR]-am)/asd),lab[TR]); pl[TE]=lr.decision_function(np.nan_to_num((A[TE]-am)/asd))
        aucs.append(roc_auc_score(lab,pn)); aucl.append(roc_auc_score(lab,pl))
        # paired accuracy: is intervention score > baseline score within person
    print(f'{name}: BiLSTM AUC {np.mean(aucs):.3f} (sd {np.std(aucs):.3f}) | logistic(agg) AUC {np.mean(aucl):.3f}')
run(pb,pi,'24h profile'); run(sb,si,'336h sequence')
