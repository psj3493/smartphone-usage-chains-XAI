"""HSIC feature groups (label-free) on pooled window cells; same estimator as repo (RBF, median heuristic,
tr(HKH HLH)/(n-1)^2), computed via precomputed centred kernels, then repo eigengap + spectral clustering."""
import sys, json, numpy as np
sys.path.insert(0,'gsshap_repo')
from gsshap.hsic import spectral_cluster_hsic_affinity
Z=np.load('windows_T24.npz',allow_pickle=True); X=Z['X']; F=list(Z['feats'])
NB=45; cells=X.reshape(-1,X.shape[2]); cells=cells[~np.isnan(cells[:,:NB]).any(1)]; cells=cells[np.expm1(cells[:,:6]).sum(1)>0]  # active hours only
mu=cells.mean(0); sd=cells.std(0)+1e-6; cells=(cells-mu)/sd
rng=np.random.default_rng(42); n=1500; S=cells[rng.choice(len(cells),n,replace=False)].astype(np.float32)
H=np.eye(n,dtype=np.float32)-1.0/n
Kc=[]
for d in range(S.shape[1]):
    x=S[:,d:d+1]; D2=(x-x.T)**2; med=np.median(D2); sig2=med+1e-8
    K=np.exp(-D2/(2*sig2+1e-8)).astype(np.float32); Kc.append(H@K@H)
Dn=len(Kc); M=np.zeros((Dn,Dn),np.float32)
for i in range(Dn):
    for j in range(i,Dn): M[i,j]=M[j,i]=float((Kc[i]*Kc[j].T).sum()/((n-1)**2))
groups=spectral_cluster_hsic_affinity(M,seed=42)
json.dump({'groups':groups,'names':[[F[i] for i in g] for g in groups]},open('hsic_groups_active.json','w'),ensure_ascii=False,indent=1)
np.save('hsic_matrix_active.npy',M)
for k,g in enumerate(groups): print(k,[F[i] for i in g])
