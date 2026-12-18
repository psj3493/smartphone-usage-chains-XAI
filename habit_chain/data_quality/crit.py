import pandas as pd, numpy as np, glob, os
from scipy.stats import spearmanr
cat={'messenger':['카카오톡','com.kakao.talk','메시지','org.telegram.messenger','com.samsung.android.messaging','LINE','jp.naver.line.android'],
'sns':['Instagram','com.instagram.android','X','com.twitter.android','com.instagram.barcelona','Threads','Facebook','com.facebook.katana','에브리타임','네이버 카페','Band','com.nhn.android.band'],
'video':['YouTube','com.google.android.youtube','com.frograms.watcha','Netflix','com.netflix.mediaclient','TikTok','com.zhiliaoapp.musically','치지직','SOOP','com.ss.android.ugc.trill','TVING','쿠팡플레이']}
inv={a:k for k,v in cat.items() for a in v}
L=['One UI 홈','bitpit.launcher','com.teslacoilsw.launcher','POCO 런처','시스템 UI','Android 시스템','IntentResolver','권한 관리자']
rows=[]
for f in sorted(glob.glob('logs/*.csv')):
    d=pd.read_csv(f,usecols=['timestamp','screen_state','top_app','intervention_yn'],encoding='utf-8-sig',dtype=str)
    d['ts']=pd.to_datetime(d.timestamp); d=d.sort_values('ts',kind='stable')
    iv=d.loc[d.intervention_yn.notna(),'ts'].min().normalize(); d=d[d.ts<iv]
    e=d[d.top_app.notna()|d.screen_state.notna()].copy()
    e['ev']=np.where(e.top_app.notna(),e.top_app,np.where(e.screen_state.str.endswith('OFF'),'__OFF','__ON'))
    e['dur']=(e.ts.shift(-1)-e.ts).dt.total_seconds().clip(upper=1800)
    a=e[~e.ev.str.startswith('__')&~e.ev.isin(L)].copy(); a['c']=a.ev.map(inv).fillna('other')
    tot=a.dur.sum()
    on=e[e.ev=='__ON']; offn=e[e.ev=='__OFF']
    # screen sessions and short checks (<30s)
    ss=e[e.ev.isin(['__ON','__OFF'])]; ss=ss[ss.ev!=ss.ev.shift()]; ss['len']=(ss.ts.shift(-1)-ss.ts).dt.total_seconds(); ons=ss[ss.ev=='__ON']
    night=a[a.ts.dt.hour.isin([0,1,2,3,4])]
    rows.append(dict(id=os.path.basename(f)[:4],app_min=tot/60/14,night_min=night.dur.sum()/60/14,screen_on=len(ons)/14,
       short_checks=(ons.len<30).sum()/14,msg_share=a[a.c=='messenger'].dur.sum()/tot,sns_share=a[a.c=='sns'].dur.sum()/tot,
       social_share=a[a.c.isin(['messenger','sns'])].dur.sum()/tot,video_share=a[a.c=='video'].dur.sum()/tot))
B=pd.DataFrame(rows)
s=pd.read_csv('survey_raw.csv',encoding='utf-8-sig',dtype=str)
mp={'전혀 그렇지 않다.':1,'그렇지 않다.':2,'약간 그렇지 않다.':3,'약간 그렇다.':4,'그렇다.':5,'매우 그렇다.':6}
A=s.iloc[:,10:43].apply(lambda c:c.str.strip().map(mp)); A.columns=[f'i{k}' for k in range(1,34)]
H=s.iloc[:,43:55].apply(lambda c:c.str.strip().map(mp))
Q=pd.DataFrame({'id':s.iloc[:,0],'sleep_h':pd.to_numeric(s.iloc[:,9],errors='coerce')}).join(A)
Q['SAS']=A.sum(axis=1); Q['SRHI']=H.sum(axis=1)
sub={'S_disturb':range(1,7),'S_positive':range(7,11),'S_withdraw':range(11,17),'S_relation':range(17,22),'S_overuse':range(22,31),'S_depend':range(31,34)}
for k,v in sub.items(): Q[k]=A[[f'i{i}' for i in v]].mean(axis=1)
g=pd.read_csv('merged_basic.csv')[['id','q8','age']]
M=B.merge(Q,on='id').merge(g,on='id'); print('n',len(M))
def show(a,b,lab):
    r=spearmanr(M[a],M[b]); print(f'{lab:60s} rho={r.statistic:+.2f} p={r.pvalue:.3f}')
print('--- 문항-행동 준거 (사전 가설)')
show('i3','night_min','i3 잠을 충분히 못 잔다 vs 심야(0-5시) 사용')
show('i3','sleep_h','i3 잠을 충분히 못 잔다 vs 자기보고 수면시간')
show('night_min','sleep_h','심야 사용 vs 자기보고 수면시간')
show('i31','screen_on','i31 점점 더 자주 확인 vs 화면 켜짐 횟수')
show('i31','short_checks','i31 vs 30초 미만 짧은 확인')
show('i22','app_min','i22 사용시간 조절 어렵다 vs 앱 사용시간')
show('i24','app_min','i24 시간 많이 허비 vs 앱 사용시간')
show('S_overuse','app_min','과사용/조절실패 하위척도 vs 앱 사용시간')
show('S_relation','social_share','대인관계 하위척도 vs 메신저+SNS 비중')
show('S_relation','msg_share','대인관계 하위척도 vs 메신저 비중')
show('i17','msg_share','i17 친구 연락 스마트폰이 편함 vs 메신저 비중')
show('S_positive','video_share','긍정기대 하위척도 vs 동영상 비중')
show('SRHI','screen_on','습관(SRHI) vs 화면 켜짐 횟수')
show('SRHI','short_checks','습관(SRHI) vs 짧은 확인')
print('--- 하위척도 x 행동 전체')
print('--- 집단 타당도: 줄일 의향(Q8)별 SAS 중앙값'); print(M.groupby('q8').SAS.agg(['count','median']))
M.to_csv('criterion.csv',index=False)
