import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
GR=['MSG','SNS','CONTENT','GAME','INFO','LIFE']; TR=[f'tr_{a}_{b}' for a in GR for b in GR]
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[H.in_analysis==1]
D=H.groupby(['id','day']).agg(use=('use_total','sum'),valid=('valid_day','first'),**{c:(c,'sum') for c in TR}).reset_index()
D=D[D.valid==1]
b=D[D.day<0].groupby('id').use.mean()
early=D[(D.day>=0)&(D.day<=6)].groupby('id').use.mean(); late=D[(D.day>=14)&(D.day<=20)].groupby('id').use.mean()
er=1-early/b; lr=1-late/b
typ=pd.Series(np.where(er<0.10,'nonresponder',np.where(lr>=0.5*er,'sustained','fading')),index=b.index)
print(typ.value_counts().to_dict())
print(pd.DataFrame({'early_red':er,'late_red':lr,'type':typ}).groupby('type')[['early_red','late_red']].median().round(3))
# transition rate per hour of use, by period
D['period']=pd.cut(D.day,[-15,-1,6,13,20],labels=['base','wk1','wk2','wk3'])
P=D.groupby(['id','period'])[['use']+TR].sum()
R=P[TR].div(P.use/60,axis=0)  # transitions per hour of use
R['tr_all']=P[TR].sum(1)/(P.use/60)
R=R.reset_index(); R['type']=R.id.map(typ)
print('\nAll transitions per hour of use (median) by type x period')
print(R.pivot_table(index='type',columns='period',values='tr_all',aggfunc='median').round(1))
# which pairs change most from base to wk1 and wk3, by type (median of within-person % change)
out=[]
for t in ['sustained','fading','nonresponder']:
    ids=typ[typ==t].index
    for c in TR:
        w=R[R.id.isin(ids)].pivot(index='id',columns='period',values=c)
        for per in ['wk1','wk3']:
            d=(w[per]-w['base']); base=w['base'].median()
            if base<0.5: continue
            p=wilcoxon(d.dropna()).pvalue if d.dropna().abs().sum()>0 else 1
            out.append((t,c,per,round(base,2),round(d.median(),2),round(d.median()/base*100,1),round(p,3)))
O=pd.DataFrame(out,columns=['type','pair','period','base_median','chg_median','chg_pct','p'])
for t in ['sustained','fading','nonresponder']:
    print(f'\n== {t}: largest median changes (per hour of use)')
    x=O[O.type==t].copy(); x['abs']=x.chg_pct.abs()
    print(x.sort_values('abs',ascending=False).head(8).drop(columns='abs').to_string(index=False))
typ.rename('type').to_csv('inputs/response_types.csv',encoding='utf-8-sig')
