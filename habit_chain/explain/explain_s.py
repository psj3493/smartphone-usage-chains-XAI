"""Out-of-sample GS-SHAP for next-hour use: each sample is explained by the fold model in which its person
was held out. Uses repo segment_groups_by_mmd / build_group_segment_players / shapley_for_one_sample.
Context channels (hour, weekend, intervention) are not players: kept at true values via the score function."""
import sys, json, time, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0,'gsshap_repo')
from gsshap.models import build_sequence_model, BiLSTMSeqModel
from gsshap.explainers import segment_groups_by_mmd, build_group_segment_players
from gsshap.shapley import shapley_for_one_sample
torch.set_num_threads(2)
p=argparse.ArgumentParser(); p.add_argument('--backbone',default='transformer'); p.add_argument('--per',type=int,default=20)
p.add_argument('--perms',type=int,default=100); p.add_argument('--ids',default='all'); p.add_argument('--limit',type=int,default=0)
p.add_argument('--out',default=None); p.add_argument('--alpha',type=float,default=0.05); p.add_argument('--minseg',type=int,default=4)
p.add_argument('--groups',default='hsic_groups_beh_K5.json'); p.add_argument('--wins',default=None); a=p.parse_args()
Z=np.load('windows_T24.npz',allow_pickle=True); X,y,ids,days=Z['X'],Z['y'],Z['id'],Z['day']; hours=Z['hour']
G=json.load(open(a.groups))['groups']; NB=45; CTX=list(range(45,49))
GNAME=['functional','sns','content','game','screen']
period=np.select([days<0,days<=6,days<=13],['base','wk1','wk2'],'wk3')
# sample windows per person x period (fixed seed)
rng=np.random.default_rng(0); pick=[]
for pid in np.unique(ids):
    for per in ['base','wk1','wk2','wk3']:
        cand=np.where((ids==pid)&(period==per))[0]
        if len(cand): pick+=list(rng.choice(cand,min(a.per,len(cand)),replace=False))
pick=np.array(sorted(pick))
if a.ids!='all': pick=pick[np.isin(ids[pick],a.ids.split(','))]
if a.limit: pick=pick[:a.limit]
if a.wins: pick=np.load(a.wins)
# fold lookup and models
models={}
for fi in range(5):
    c=torch.load(f'model_{a.backbone}_f{fi}.pt',weights_only=False)
    m=(BiLSTMSeqModel(c['D'],c['hidden'],1,1,dropout=0.2,task='reg') if a.backbone=='bilstm' else build_sequence_model(a.backbone,input_dim=c['D'],hidden_dim=c['hidden'],num_layers=1,output_dim=1,dropout=0.2,task='reg'))
    m.load_state_dict(c['state']); m.eval(); models[fi]=(m,c['mu'],c['sd'],set(c['te'].tolist()))
fold_of={i:fi for fi,(m,mu,sd,te) in models.items() for i in te}
def scale(x,mu,sd):
    x=x.copy(); x[:,:NB]=np.nan_to_num((x[:,:NB]-mu)/sd,nan=0.0); return x.astype(np.float32)
base_mean=np.zeros(49,np.float32)   # behavioural channels are standardised -> training mean 0 (mean replacement)
rows=[]; t0=time.time()
for n,i in enumerate(pick):
    fi=fold_of[i]; m,mu,sd,_=models[fi]
    x=scale(X[i],mu,sd)
    def score(xb,x=x,m=m):
        xb=np.array(xb,np.float32); xb[:,:,CTX]=x[None,:,CTX]          # context always present
        with torch.no_grad(): return (m(torch.from_numpy(xb))*60).numpy()
    segs=segment_groups_by_mmd(x,G,min_seg_len=a.minseg,max_segments=4,threshold_alpha=a.alpha,threshold_permutations=50,seed=int(i))
    players=build_group_segment_players(G,segs)
    phi=shapley_for_one_sample(x,players,base_mean,score,num_permutations=a.perms,batch_size=256,rng=np.random.default_rng(int(i)))
    f_full=float(score(x[None])[0]); xb=np.broadcast_to(base_mean,x.shape).copy(); f_base=float(score(xb[None])[0])
    for pl,v in zip(players,phi):
        t0_,t1_=pl['time_range']
        rows.append((ids[i],hours[i],int(days[i]),period[i],int(i),GNAME[pl['group_id']],pl['segment_id'],t0_,t1_,float(v),f_full,f_base,float(y[i])))
    if (n+1)%50==0: print(f'{n+1}/{len(pick)} {time.time()-t0:.0f}s',flush=True)
cols=['id','hour','day','period','win','group','segment','t0','t1','phi','f_full','f_base','y']
out=a.out or f'gsshap_{a.backbone}.csv'
pd.DataFrame(rows,columns=cols).to_csv(out,index=False)
print('done',len(pick),'samples',f'{time.time()-t0:.0f}s ->',out)
