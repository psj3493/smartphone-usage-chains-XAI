import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import mannwhitneyu, kruskal, spearmanr, chi2_contingency
from statsmodels.stats.multitest import multipletests
d=pd.concat([pd.read_csv('gs_tr_a.csv'),pd.read_csv('gs_tr_b.csv')])
typ=pd.read_csv('inputs/response_types.csv',encoding='utf-8-sig',index_col=0).type
GN=['functional','sns','content','game','screen']; IMM=['sns','content','game']
W=d.groupby(['id','period','win','group']).agg(phi=('phi','sum'),hour=('hour','first')).reset_index()
W['abs']=W.phi.abs(); W['clock']=pd.to_datetime(W.hour).dt.hour
# ---- temporal immersive importance (all participants), circular 3-pt smoothing, peak & onset (30% rule)
imm=W[W.group.isin(IMM)].groupby(['win','clock'])['abs'].sum().groupby('clock').mean().reindex(range(24))
sm=(imm.shift(1,fill_value=imm.iloc[-1])+imm+imm.shift(-1,fill_value=imm.iloc[0]))/3
print('immersive |phi| by clock (smoothed):',sm.round(2).to_dict())
lo=sm.min(); rng=sm.max()-lo; rel=(sm-lo)/rng
peak=int(sm.idxmax()); h=peak; steps=0
while steps<23 and rel[(h-1)%24]>0.30: h=(h-1)%24; steps+=1
onset=h; print('peak',peak,'onset',onset,'(relative 30% threshold above trough)')
hours=[(onset+i)%24 for i in range(((peak-onset)%24)+1)]
# ---- state ratios within pre-peak hours (baseline period, valid days), hourly table
H=pd.read_csv('inputs/hourly_features.csv',encoding='utf-8-sig'); H=H[(H.in_analysis==1)&(H.valid_day==1)&(H.observed==1)]
U=H[[f'use_{g}' for g in ['MSG','SNS','CONTENT','GAME','INFO','LIFE']]]
H['func']=U[['use_MSG','use_INFO','use_LIFE']].sum(1); H['immu']=U[['use_SNS','use_CONTENT','use_GAME']].sum(1)
H['state']=np.select([H.use_total<1,H.immu>H.func],['no use','immersive-dominant'],'functional-dominant')
H['imm_chain']=H[[f'tr_{a}_{b}' for a in ['SNS','CONTENT','GAME'] for b in ['SNS','CONTENT','GAME']]].sum(1)>0
def ratios(sub):
    r=sub.groupby('id').state.value_counts(normalize=True).unstack(fill_value=0)
    r['immersive-chain hour']=sub.groupby('id').imm_chain.mean(); r['short-check ratio']=sub.groupby('id').short_checks.sum()/sub.groupby('id').screen_sessions.sum().replace(0,np.nan)
    return r
rows=[]
for per,cond in [('pre-intervention',H.day<0),('intervention wk3',H.day>=14)]:
    for win_name,hs in [('pre-peak',hours),('other hours',[x for x in range(24) if x not in hours])]:
        R=ratios(H[cond&H.hour_of_day.isin(hs)]); R['type']=R.index.map(typ)
        for c in ['no use','functional-dominant','immersive-dominant','immersive-chain hour','short-check ratio']:
            for a,b in [('sustained','fading'),('sustained','nonresponder'),('fading','nonresponder')]:
                x,y=R[R.type==a][c].dropna(),R[R.type==b][c].dropna()
                rows.append((per,win_name,c,f'{a} - {b}',x.median(),y.median(),x.median()-y.median(),mannwhitneyu(x,y).pvalue))
T=pd.DataFrame(rows,columns=['period','hours','state','contrast','med_a','med_b','diff','p'])
T['q']=T.groupby(['period','hours']).p.transform(lambda p:multipletests(p,method='fdr_bh')[1])
pd.set_option('display.width',220)
print('\npre-peak hours:',hours)
print(T[T.p<.10].round(3).to_string(index=False))
T.to_csv('prepeak_tests.csv',index=False)
# medians table by type
for per,cond in [('pre',H.day<0),('wk3',H.day>=14)]:
    R=ratios(H[cond&H.hour_of_day.isin(hours)]); R['type']=R.index.map(typ); print(per,'\n',R.groupby('type').median().round(3))
# ---- overdependence relation
L=pd.read_csv('inputs/overdependence_levels.csv',encoding='utf-8-sig').set_index('id')
B=W[W.period=='base'].groupby(['id','win','group'])['abs'].sum().unstack()[GN]
share=B.div(B.sum(1),axis=0).groupby('id').mean(); share['immersive']=share[IMM].sum(1)
P=share.join(L[['sas_total','srhi_total','level']]).join(pd.read_csv('inputs/id_map.csv',encoding='utf-8-sig').set_index('id')[['age']])
P['type']=P.index.map(typ)
print('\n[overdependence] Spearman with baseline |phi| shares')
for c in ['functional','immersive','sns','content','game','screen']:
    r1=spearmanr(P[c],P.sas_total); r2=spearmanr(P[c],P.srhi_total)
    ry=P[c].rank()-np.polyval(np.polyfit(P.age.rank(),P[c].rank(),1),P.age.rank()); rs=P.sas_total.rank()-np.polyval(np.polyfit(P.age.rank(),P.sas_total.rank(),1),P.age.rank())
    print(f'{c:11s} SAS rho {r1.statistic:+.2f} p={r1.pvalue:.3f} | age-partial {spearmanr(ry,rs).statistic:+.2f} p={spearmanr(ry,rs).pvalue:.3f} | SRHI rho {r2.statistic:+.2f} p={r2.pvalue:.3f}')
print('immersive share by level:',P.groupby('level').immersive.median().round(3).to_dict(),'KW p',round(kruskal(*[g.immersive for _,g in P.groupby('level')]).pvalue,3))
ct=pd.crosstab(P.type,P.level); print(ct); print('chi2 p',round(chi2_contingency(ct)[1],3))
print('SAS by type median',P.groupby('type').sas_total.median().to_dict(),'KW p',round(kruskal(*[g.sas_total for _,g in P.groupby('type')]).pvalue,3))
P.to_csv('od_relation.csv')
