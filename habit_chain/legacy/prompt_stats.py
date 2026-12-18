import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import mannwhitneyu, wilcoxon, kruskal
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
E=pd.read_csv('prompt_events.csv'); T=['sustained','fading','nonresponder']
# person x week means
P=E.groupby(['id','type','week']).agg(d_imm=('d_imm','mean'),d_fun=('d_fun','mean'),pre_imm=('pre_imm','mean'),post_imm=('post_imm','mean'),in_imm=('in_imm','mean')).reset_index()
X=E[E.in_imm].groupby(['id','type','week']).left5.mean().rename('left5').reset_index(); P=P.merge(X,on=['id','type','week'],how='left')
print('[1] Prompt effect on immersive minutes in 30 min after vs before, DiD vs same clock on pre days (person-week means; median)')
print(P.pivot_table(index='type',columns='week',values='d_imm',aggfunc='median').round(2))
print('[2] same for functional'); print(P.pivot_table(index='type',columns='week',values='d_fun',aggfunc='median').round(2))
print('[3] share of prompts arriving while in an immersive app'); print(P.pivot_table(index='type',columns='week',values='in_imm',aggfunc='median').round(3))
print('[4] P(leave immersive app within 5 min | in immersive app at prompt)'); print(P.pivot_table(index='type',columns='week',values='left5',aggfunc='median').round(3))
# one-sample: is the prompt effect < 0 within type (Wilcoxon across persons, week-averaged)
pp=P.groupby(['id','type'])[['d_imm','d_fun','left5']].mean().reset_index()
for t in T:
    x=pp[pp.type==t]; print(t,'d_imm median %.2f p=%.3f'%(x.d_imm.median(),wilcoxon(x.d_imm).pvalue),'| d_fun median %.2f p=%.3f'%(x.d_fun.median(),wilcoxon(x.d_fun).pvalue))
rows=[]
for c in ['d_imm','d_fun','left5']:
    for w in [1,2,3,'all']:
        Z=pp if w=='all' else P[P.week==w]
        for a,b in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]:
            x,y=Z[Z.type==a][c].dropna(),Z[Z.type==b][c].dropna(); rows.append((c,w,f'{a}-{b}',x.median()-y.median(),mannwhitneyu(x,y).pvalue))
R=pd.DataFrame(rows,columns=['measure','week','contrast','diff_median','p']); R['q']=multipletests(R.p,method='fdr_bh')[1]
print(R[R.p<.10].round(3).to_string(index=False))
# habituation: within-type slope of prompt effect across weeks (mixed model on prompt level)
E['wk']=E.week-1
for t in T:
    m=smf.mixedlm('d_imm ~ wk',E[E.type==t],groups=E[E.type==t].id).fit(reml=False)
    print(f'habituation {t}: intercept {m.params.Intercept:.2f}, slope per week {m.params.wk:+.2f} (p={m.pvalues.wk:.3f})')
m=smf.mixedlm('d_imm ~ wk*C(type, Treatment("nonresponder"))',E,groups=E.id).fit(reml=False); print(m.summary().tables[1].round(3))
P.to_csv('prompt_person_week.csv',index=False)
