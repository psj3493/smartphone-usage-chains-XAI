import sys, numpy as np, torch, torch.nn as nn, warnings; warnings.filterwarnings('ignore')

from data import load
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
torch.set_num_threads(2)
ids,seq,prof,y,S,P=load('base')
N=len(ids); days=seq.reshape(N,14,24,-1)            # person x day x hour x D
class M(nn.Module):
    def __init__(s,D,ds,h=32):
        super().__init__(); s.lstm=nn.LSTM(D,h,batch_first=True,bidirectional=True); s.fc=nn.Sequential(nn.Linear(2*h+ds,h),nn.ReLU(),nn.Dropout(.3),nn.Linear(h,1))
    def forward(s,x,st): o,_=s.lstm(x); return s.fc(torch.cat([o[:,-1,:],st],1)).squeeze(-1)
R2=[];RHO=[]
for rep in range(5):
    kf=KFold(5,shuffle=True,random_state=rep); pred=np.zeros(N)
    for tr,te in kf.split(y):
        ym,ys=y[tr].mean(),y[tr].std(); z=(y-ym)/ys; Sm,Ss=S[tr].mean(0),S[tr].std(0)+1e-6; Sz=(S-Sm)/Ss
        Xtr=days[tr].reshape(-1,24,days.shape[-1]); mu=np.nanmean(Xtr,(0,1)); sd=np.nanstd(Xtr,(0,1))+1e-6
        f=lambda X: np.nan_to_num((X-mu)/sd,nan=0.0)
        Xt=torch.tensor(f(Xtr),dtype=torch.float32); St=torch.tensor(np.repeat(Sz[tr],14,0),dtype=torch.float32); yt=torch.tensor(np.repeat(z[tr],14),dtype=torch.float32)
        torch.manual_seed(rep); m=M(Xt.shape[2],2); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2)
        for ep in range(25):
            m.train(); perm=torch.randperm(len(yt))
            for k in range(0,len(yt),64):
                ix=perm[k:k+64]; opt.zero_grad(); l=((m(Xt[ix],St[ix])-yt[ix])**2).mean(); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            for i in te:
                p=m(torch.tensor(f(days[i]),dtype=torch.float32),torch.tensor(np.repeat(Sz[i:i+1],14,0),dtype=torch.float32)).numpy()
                pred[i]=p.mean()*ys+ym
    e=pred-y; R2.append(1-(e**2).sum()/((y-y.mean())**2).sum()); RHO.append(spearmanr(pred,y).statistic)
print(f'daily-sample BiLSTM: R2_oos {np.mean(R2):+.3f} (sd {np.std(R2):.3f}), rho {np.mean(RHO):+.3f}')
