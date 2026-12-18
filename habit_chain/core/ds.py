"""Build sliding windows: previous T hours of hourly features -> next-hour app use (minutes)."""
import numpy as np, pandas as pd
GR=['MSG','SNS','CONTENT','GAME','INFO','LIFE']
BEHAV=[f'use_{g}' for g in GR]+['app_sessions','screen_sessions','short_checks']+[f'tr_{a}_{b}' for a in GR for b in GR]
CTX=['hour_sin','hour_cos','weekend','intervention']
FEATS=BEHAV+CTX
def build(T=24, path='inputs/hourly_features.csv', out='windows_T24.npz'):
    H=pd.read_csv(path,encoding='utf-8-sig'); H=H[H.in_analysis==1].sort_values(['id','hour']).reset_index(drop=True)
    V=H[FEATS].values.astype(np.float32); V[:,:len(BEHAV)]=np.log1p(V[:,:len(BEHAV)])
    obs=H.observed.values==1
    V[~obs,:len(BEHAV)]=np.nan                     # unobserved hours -> missing (filled after scaling)
    X=[];y=[];meta=[]
    for pid,idx in H.groupby('id').indices.items():
        idx=np.sort(idx)
        for k in range(T,len(idx)):
            t=idx[k]; w=idx[k-T:k]
            if not obs[t] or obs[w].mean()<0.9: continue   # target observed, >=90% of window observed
            X.append(V[w]); y.append(H.use_total.values[t]); meta.append((pid,H.hour.values[t],H.day.values[t]))
    X=np.stack(X); y=np.array(y,np.float32); M=pd.DataFrame(meta,columns=['id','hour','day'])
    np.savez_compressed(out,X=X,y=y,id=M.id.values,hour=M.hour.values.astype(str),day=M.day.values,feats=np.array(FEATS))
    print(X.shape, len(np.unique(M.id)), 'mean y',y.mean().round(2))
if __name__=='__main__': build()
