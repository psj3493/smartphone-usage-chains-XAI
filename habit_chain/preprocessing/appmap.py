import pandas as pd, re
s=pd.read_csv('app_stats.csv',encoding='utf-8-sig')
# ---- aliases: raw -> canonical
ALIAS={'통화':'전화','에이닷 전화':'전화','넘버플러스Ⅱ':'전화','포토 에디터':'갤러리','com.samsung.android.dialer':'전화','com.skt.prod.dialer':'전화','com.google.android.youtube':'YouTube','app.revanced.android.youtube':'YouTube','YouTube ReVanced':'YouTube',
'com.instagram.android':'Instagram','com.android.chrome':'Chrome','com.sec.android.app.sbrowser':'삼성 브라우저',
'com.kakao.talk':'카카오톡','com.nhn.android.search':'NAVER','com.google.android.googlequicksearchbox':'Google',
'com.nhn.android.webtoon':'네이버 웹툰','com.nhn.android.nmap':'네이버지도','네이버 지도':'네이버지도','com.twitter.android':'X',
'com.instagram.barcelona':'Threads','com.openai.chatgpt':'ChatGPT','com.towneers.www':'당근','com.cashwalk.cashwalk':'캐시워크',
'net.daum.android.map':'카카오맵','com.coupang.mobile':'쿠팡','com.everytime.v2':'에브리타임','com.netflix.mediaclient':'넷플릭스',
'com.ss.android.ugc.tiktok.lite':'TikTok-Lite','viva.republica.toss':'토스','com.discord':'Discord','org.telegram.messenger':'Telegram',
'com.facebook.katana':'Facebook','com.nhn.android.navercafe':'네이버 카페','net.daum.android.cafe':'다음카페','com.naverfin.payapp':'네이버페이',
'com.samsung.android.calendar':'캘린더','com.sec.android.app.popupcalculator':'계산기','com.samsung.android.app.notes':'삼성 노트',
'com.anthropic.claude':'Claude','com.brave.browser':'Brave','us.zoom.videomeetings':'Zoom','com.nhn.android.blog':'네이버 블로그',
'com.nhn.android.band':'BAND','com.google.android.gm':'Gmail','com.coupang.mobile.eats':'쿠팡이츠','com.fineapp.yogiyo':'요기요',
'com.duolingo':'듀오링고','com.nianticlabs.pokemongo':'Pokémon GO','com.kakaobank.channel':'카카오뱅크','com.starbucks.co':'스타벅스',
'com.croquis.zigzag':'지그재그','com.chbreeze.jikbang4a':'직방','com.ilevit.alwayz.android':'올웨이즈','kr.co.hotseller.moneycoon':'머니쿤',
'com.cookapps.catshinobi':'냥냥 시노비','com.MelsoftGames.FamilyIslandFarm':'Family Island','com.vigafun.funfinity.foodhunt':'Food Hunt',
'com.cedargames.mysterytown':'미스터리 타운','jp.co.applibot.chiikawapocketgl':'Chiikawa Pocket','com.google.android.apps.maps':'Google 지도',
'com.sec.android.app.voicenote':'음성 녹음','com.idincu.ovey.android':'오베이','com.rainist.banksalad2':'뱅크샐러드','com.ssfshop.app':'SSF',
'com.kakao.taxi':'카카오 T','com.skt.tmap.ku':'TMAP','com.iloen.melonticket':'멜론티켓','com.google.android.apps.docs':'Google Drive',
'com.nhn.android.calendar':'네이버 캘린더','com.ebay.kr.gmarket':'G마켓','com.zzkko':'SHEIN','com.alibaba.aliexpresshd':'AliExpress',
'com.cultsotry.yanolja.nativeapp':'야놀자','com.samsung.android.spay':'삼성 월렛','com.lottemembers.android':'엘포인트','com.oliveyoung':'올리브영',
'com.banhala.android':'에이블리','com.shinhan.sbanking':'신한 SOL','com.kbankwith.smartbank':'케이뱅크','com.wooriwm.txsmart':'우리WON',
'com.uxlayer.wipoint':'위포인트','com.astroframe.seoulbus':'서울버스','net.orizinal.subway':'지하철','teamDoppelGanger.SmarterSubway':'지하철종결자'}
SYS=set('One UI 홈|bitpit.launcher|com.teslacoilsw.launcher|POCO 런처|시스템 UI|Android 시스템|IntentResolver|권한 관리자|소프트웨어 업데이트|재난문자|com.google.android.cellbroadcastreceiver|com.android.dreams.basic|설정|Google Play 서비스|com.sampleapp|Research Logger|두루미 다이어트 (임상시험용)|보안 폴더|com.google.android.photopicker|삼성 캡처|내 파일|Google Play 스토어|패키지 설치 관리자|Samsung Keyboard'.split('|'))
G={}
def put(g,names):
    for n in names.split('|'): G[n.strip()]=g
put('MSG','카카오톡|메시지|통화|전화|에이닷 전화|Telegram|Discord|Zoom|Meet|Gmail|넘버플러스Ⅱ|com.samsung.android.messaging|LINE|jp.naver.line.android|com.google.android.apps.messaging|com.samsung.android.dialer|com.skt.prod.dialer|Teams|Slack|카카오워크|WhatsApp|Messenger')
put('SNS','Instagram|X|Threads|Facebook|에브리타임|네이버 카페|다음카페|BAND|네이버 블로그|소모임|위피|문토|com.dcinside.app.android|com.postype.play|live.arca.android.playstore|Pinterest|Reddit|블라인드|리멤버|LinkedIn|틱톡|Snapchat|Bluesky|더쿠|에펨코리아|뽐뿌|당근')
put('CONTENT','YouTube|TikTok-Lite|TikTok|넷플릭스|치지직|SOOP|TVING|네이버 웹툰|카카오페이지|Melon|Spotify|YouTube Music|스푼|com.novelpia.android.me|com.joara.mobile|com.initialcoms.ridi|리디|문피아|시리즈|com.nhn.android.nbooks|kr.co.mlab.nview|xyz.quaver.pupil|Vigloo|com.wrtn.character|크랙|쿠팡플레이|com.coupang.mobile.play|웨이브|왓챠|com.frograms.watcha|디즈니+|음악 플레이어|com.sec.android.app.music|FLO|지니뮤직|bugs|com.x.aniimos|피클|WePlay|Dream')
put('INFO','Chrome|삼성 브라우저|NAVER|Google|Whale|Brave|Opera|ChatGPT|Claude|맥스 AI|Gemini|Perplexity|daum|Daum|com.nhn.android.naverdic|네이버 뉴스|날씨|Firefox|Edge|Microsoft Edge|뤼튼|에이닷')
put('GAME','오락:|MH Now|쿠키런: 크럼블|Pokémon GO|Food Hunt|냥냥 시노비|Family Island|Hole Stars|Chiikawa Pocket|화이트아웃서바이벌|미스터리 타운|Loop King|Cat Gunner|퍼즐 앤 카오스|Royal Match|MONOPOLY GO|MHOutlanders|포켓몬 카드 게임|냥코 대전쟁|Block Blast!|Homescapes|Tennis Clash|타이니팜®|컬러스위퍼|Immortal|지으니어스|net.kernys.aooni|com.Romanbard.Jumo|com.AbleGames.DalToKi|com.neovinci.chefchosun|com.mgame.gsir|com.focopia|com.growup.lvup|com.tapnine.blackhole|com.humble.SlayTheSpire|com.matteljv.uno|com.easybrain.brainy.joygame|ee.dustland.android.dustlandsudoku|com.beamoperations|gridplus.busjam.carpuzzle|com.global.pnckkr|com.combo.yarnflow|com.cat.defenders.shelling.snake.and|com.tmtmapp.beommusa|com.riftsky.mhg.kr.gp|com.hariwn.legendofcivilizations|com.jushine.cstandard|com.reign.gentle|color.number.paint.pixle.art.sort.jigsaw|com.shimmergames.tenants.gp|net.kairosoft.android.demoncastle|com.rogueuniongames.pickaxekingisland|com.gaman.games.leek.factory.tycoon|com.aigrind.warspear|com.rayark.deemo2|com.nianticlabs.pikmin|com.newmoonproduction.sunshineisland|com.androbaby.original2048|com.screw3d.match.nuts.bolts.pin.jam.away.puzzle|com.Nishant.Singh.DroidTimelapse')
G['com.Nishant.Singh.DroidTimelapse']='LIFE'
for n in ['com.NHNEnt.MSudda']: G[n]='GAME'
for n in ['com.korail.talk','com.iloen.melonticket','com.pickpleresearch']: G[n]='LIFE'
GAMEPAT=re.compile(r'game|games|supercell|netmarble|nexon|riotgames|blizzard|mihoyo|hoyoverse|kakaogames|devsisters|roblox|puzzle|match|merge|tycoon|idle|defen|rpg|pokemon|playrix|nvsgames|netease|ncsoft|com2us|percent|kairosoft|monopoly|solitaire|sudoku|jigsaw|ludo|chess|casino|slots|poker|tetris|2048|smilegate|krafton|pubg|gravity|shift\.|moonton|lilith|funplus|zynga|king\.com|playtika|scopely|habby|voodoo|lionstudios|supersonic|azur|ketchapp|rovio|gameloft|bandai|square|sega|konami|capcom|cygames|yostar|nikke|projectmoon|limbus|cookapps|eyougame|tapnine|easybrain',re.I)
INFOPAT=re.compile(r'browser|news|chrome|search|naverdic|dictionary|wikipedia|openai|gemini|perplexity',re.I)
MSGPAT=re.compile(r'messag|messenger|talk$|dialer|telecom\.call|incallui|mail|zoom|whatsapp|line\.android|slack|teams',re.I)
CONTPAT=re.compile(r'video|webtoon|comic|novel|music|melon|genie|spotify|netflix|tving|wavve|watcha|disney|afreeca|chzzk|twitch|podcast|audiobook|tiktok|reels',re.I)
SNSPAT=re.compile(r'instagram|facebook|twitter|threads|reddit|pinterest|everytime|cafe|blog|band|dcinside|community|dating',re.I)
SYSPAT=re.compile(r'launcher|systemui|^android$|^com\.android\.(settings|systemui|permissioncontroller|packageinstaller|providers)|com\.samsung\.android\.(lool|honeyboard|incallui\.$)|keyboard|honeyboard|wallpaper|overlay|setupwizard|updater|cellbroadcast|dreams',re.I)
rows=[]
for r in s.itertuples():
    raw=r.ev; canon=ALIAS.get(raw,raw)
    if raw in SYS or canon in SYS or SYSPAT.search(raw): g,m='SYS','manual' if (raw in SYS) else 'rule'
    elif canon in G: g,m=G[canon],'manual'
    elif raw in G: g,m=G[raw],'manual'
    elif 'netflix.NGP' in raw: g,m='GAME','rule'
    elif GAMEPAT.search(raw): g,m='GAME','rule'
    elif SNSPAT.search(raw): g,m='SNS','rule'
    elif MSGPAT.search(raw): g,m='MSG','rule'
    elif CONTPAT.search(raw): g,m='CONTENT','rule'
    elif INFOPAT.search(raw): g,m='INFO','rule'
    else: g,m='LIFE','default' if r.Index>=300 else 'manual'
    rows.append(dict(raw_name=raw,canonical=canon,group=g,method=m,users=r.users,events=r.events,hours=round(r.hours,1)))
M=pd.DataFrame(rows); M.to_csv('app_map.csv',index=False,encoding='utf-8-sig')
tot=M.hours.sum()
print(M.groupby('group').agg(apps=('raw_name','size'),hours=('hours','sum')).assign(pct=lambda x:(x.hours/tot*100).round(1)))
print(M.groupby('method').hours.sum()/tot)
print(M[M.method=='rule'].head(40)[['raw_name','group','hours']].to_string())
