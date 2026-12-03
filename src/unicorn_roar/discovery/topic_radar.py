"""Unattended Topic Radar & Live Controversy Sniper for 獨角獸那麼叫 (@unicorn-roar).

V4 Comprehensive Upgrade:
1. Covers all 5 authentic @unicorn-roar content pillars:
   - `food_labeling`        : 食品品名、成分比例、產地實質轉型與法規擦邊球
   - `consumer_pricing`     : 連鎖餐飲漲價、客製化加價、縮水式通膨、通路抽成與服務費拆分
   - `wage_labor_stats`     : 薪資中位數 vs 平均數、低薪統計口徑、缺工不加薪與少子化結構矛盾
   - `industry_policy`      : 零關稅不降價、公帑補貼清庫存、農漁畜產標章保護與冷鏈迷思
   - `macro_housing_policy` : 匯率「台灣病」、人均GDP房價灌水、社宅達成率算法、租金補貼護盤與稅收超徵爭議
2. Dual-Engine Candidate Generation:
   - Engine A (Live Breaking-Event Sniper): Scans live Taiwan news streams for breaking price hikes,
     chain-store controversies, regulator audits, statistical releases, and policy disputes, turning live
     headlines into sharp @unicorn-roar event-anchored candidates.
   - Engine B (22 High-Contrast Deep Matrix Seeds): Curated institutional-contradiction seeds across all 5 pillars.
3. Full Deduplication:
   - Penalizes overlap against ALL 300+ published @unicorn-roar Long & Short titles (`reference_channel/*.json`)
   - Penalizes overlap against ALL previously produced local episodes (`runs/*/03_episode_blueprint.json`)
     so unattended runs never repeat the same topic twice.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from opencc import OpenCC
from pydantic import BaseModel, Field

from unicorn_roar.config import REFERENCE_DIR, RUNS_DIR
from unicorn_roar.discovery.web_crawler import crawl_google_news_tw, crawl_yahoo_tw_news_fulltext

_CC = OpenCC("s2twp")

ALL_PILLARS: tuple[str, ...] = (
    "food_labeling",
    "consumer_pricing",
    "wage_labor_stats",
    "industry_policy",
    "macro_housing_policy",
)


class TopicCandidate(BaseModel):
    rank: int = 0
    pillar: str
    proposed_title: str
    short_hook_question: str
    core_contradiction: str
    search_queries: list[str] = Field(default_factory=list)
    seed_headlines: list[str] = Field(default_factory=list)
    anchor_entities: list[str] = Field(default_factory=list)
    is_live_event: bool = False
    score: float = 0.0


# Live radar queries to snipe breaking Taiwanese brand/policy/statistical controversies right now
LIVE_CONTROVERSY_PROBES: dict[str, list[dict[str, str]]] = {
    "food_labeling": [
        {
            "query": "食藥署 標示不實 抽驗 點名 知名 連鎖",
            "angle": "官方抽驗點名背後：為什麼現行品名標示標準還是讓消費者買錯？",
            "reg_query": "食品安全衛生管理法 第22條 第28條 品名標示 食藥署",
        },
        {
            "query": "消基會 抽查 標示 含量 成分 誤導 台灣",
            "angle": "包裝大字宣稱與背面成分表的巨大溫差：合法擦邊球如何懲罰老實業者？",
            "reg_query": "消基會 食品標示 調查 食藥署 回應 規定",
        },
    ],
    "consumer_pricing": [
        {
            "query": "漲價 連鎖 餐飲 便當 手搖飲 網友 挨轟 台灣",
            "angle": "原物料跌的時候不降、一有風吹草動就漲價？拆解連鎖餐飲定價結構與財報真相",
            "reg_query": "台灣 外食費 CPI 主計總處 餐飲 漲價 公平會",
        },
        {
            "query": "加價 服務費 份量 縮水 門市 客製 網友 抱怨 消保官",
            "angle": "變相加價還是成本轉嫁？從門市消費爭議看台灣零售餐飲的定價話術",
            "reg_query": "消保處 餐飲 收費 標示 縮水 公平交易法",
        },
    ],
    "wage_labor_stats": [
        {
            "query": "主計總處 薪資 中位數 平均 實質經常性薪資 網友",
            "angle": "官方數據創新高、受薪族卻無感？拆解主計總處薪資統計口徑與分配盲點",
            "reg_query": "主計總處 受僱員工薪資調查 中位數 平均數 OECD 低薪",
        },
        {
            "query": "缺工 低薪 移工 最低工資 勞動部 台灣 業者",
            "angle": "一邊喊缺工倒閉、一邊開底薪請不到人？為什麼缺工總是要求降門檻而非加薪？",
            "reg_query": "勞動部 職類別薪資調查 缺工 最低工資 移工 台灣",
        },
    ],
    "industry_policy": [
        {
            "query": "零關稅 進口 本土 降價 農業部 關稅 保護 台灣",
            "angle": "關稅降了末端售價卻紋風不動？保護本土產業最後到底保護了誰的利潤？",
            "reg_query": "關稅配額 進口到岸價 零售價 農業部 經濟部 公平會",
        },
        {
            "query": "滯銷 補助 採購 農業部 公帑 過剩 班班 團膳",
            "angle": "產銷失衡就拿公帑補助清庫存？包裝成福利政策背後的產業結構死結",
            "reg_query": "農業部 產銷調節 補助 審計部 預算 檢討",
        },
    ],
    "macro_housing_policy": [
        {
            "query": "社會住宅 包租代管 租金補貼 房價 內政部 達成",
            "angle": "沒完工也算政績、發租金補貼反而幫房東護盤？台灣居住政策數字怎麼算出來的？",
            "reg_query": "內政部 國土管理署 社會住宅 興辦進度 包租代管 租金補貼 房價所得比",
        },
        {
            "query": "人均GDP 台灣病 匯率 低薪 高房價 經濟學人 央行",
            "angle": "人均GDP超車日韓，購買力卻像第三世界？拆解壓低匯率拚出口背後的財富重分配",
            "reg_query": "台灣 勞動分配率 人均GDP 購買力平價 PPP 央行 匯率 經濟學人",
        },
    ],
}


PILLAR_SEEDS: dict[str, list[dict[str, Any]]] = {
    "food_labeling": [
        {
            "probe_query": "台灣 果汁 原汁含有率 10% 標示 食藥署",
            "template_title": "只放10%濃縮汁就能畫滿整顆鮮果？超商果蔬汁「原汁含有率」標示陷阱，為何90%糖水還能合法叫果汁？",
            "short_hook": "包裝畫滿水果卻只有10%原汁？說這算果汁的人 回答我！",
            "contradiction": "包裝正面大字與鮮果圖片營造純果汁印象，但法規僅要求原汁10%以上即可標示果蔬汁，微幅比例字體卻藏在角落",
            "queries": ["台灣 果蔬汁 標示 原汁含有率 食藥署", "還原果汁 濃縮還原 無添加糖 標示 消基會", "果蔬汁品名及標示規定 10% 歐盟 日本 JAS"],
        },
        {
            "probe_query": "台灣 橄欖油 調合油 特級初榨 標示 食藥署 消基會",
            "template_title": "瓶身寫義大利橄欖油，翻過來竟是調合油？特級初榨跟精煉果渣油價差數倍，食藥署品名規範到底在護誰？",
            "short_hook": "加一點橄欖油就能叫橄欖調合油？超市買油到底怎麼看！",
            "contradiction": "高價特級初榨與精煉果渣油、調合油價差數倍，外文與圖案卻讓消費者誤認純度",
            "queries": ["台灣 橄欖油 調合油 標示 食藥署", "市售橄欖油 消基會 抽驗 標示", "包裝調合油品名標示相關規定"],
        },
        {
            "probe_query": "台灣 蜂蜜 調和蜜 不純 標示 農業部 食藥署",
            "template_title": "加了果糖漿還能擺在蜂蜜區賣？「蜂蜜含量60%」標示新制上路後，為何市售調和蜜還是讓你分不清真假？",
            "short_hook": "糖漿混一點蜜也能叫調和蜂蜜？買真蜂蜜前先看這一行字！",
            "contradiction": "蜂蜜標示新制雖要求標示蜂蜜含量百分比，但加糖蜂蜜與風味糖漿在通路陳列與命名上仍讓消費者霧裡看花",
            "queries": ["包裝蜂蜜及其糖漿類產品標示規定 食藥署", "台灣 假蜜 調和蜂蜜 消基會 標示", "國產蜂蜜 認證 標章 農業部 CNS1305"],
        },
        {
            "probe_query": "台灣 火鍋 湯底 大骨湯 雞湯粉 標示 食藥署 消基會",
            "template_title": "菜單寫熬煮十小時豚骨高湯，翻開食材登錄卻是風味粉加水？餐廳湯底標示規定為何管不到文字遊戲？",
            "short_hook": "花幾百塊喝濃郁大骨湯，結果是調味粉沖出來的？回答我！",
            "contradiction": "直接飲食場所火鍋湯底雖規定須揭露主要食材或風味調味料，但菜單行銷命名與小字揭露存在巨大落差",
            "queries": ["直接供應飲食場所火鍋類食品之湯底標示規定 食藥署", "火鍋 湯底 粉泡 消保官 稽查 標示不實", "日本 景品表示法 餐飲 菜單 標示 台灣 食安法第28條"],
        },
        {
            "probe_query": "台灣 重組肉 注脂肉 牛排 火鍋肉片 標示 食藥署",
            "template_title": "菜單寫霜降雪花牛，端上桌卻是人工血管注射油脂的「注脂肉」？食藥署強制標示後為何外食族還是狂踩雷？",
            "short_hook": "漂亮油花竟是人工打油進去的注脂肉？吃牛排火鍋前先看清楚！",
            "contradiction": "2022年起注脂肉與重組肉皆須標示僅供熟食，但平價牛排館與火鍋菜單常以雪花、霜降命名並將警語縮到極小",
            "queries": ["重組肉及注脂肉食品標示規定 食藥署", "注脂肉 雪花牛 霜降牛 稽查 標示不實 罰鍰", "重組肉 注脂肉 區別 食品安全衛生管理法"],
        },
        {
            "probe_query": "台灣 手搖飲 鮮奶茶 奶精 乳飲品 標示 食藥署 連鎖",
            "template_title": "點的是厚乳拿鐵，喝下肚卻是冰磚奶與奶精粉？手搖飲「乳品標示新制」能終結連鎖飲料店的文字遊戲嗎？",
            "short_hook": "厚乳、歐蕾、拿鐵到底哪杯才是真鮮奶？手搖飲命名話術回答我！",
            "contradiction": "手搖飲以拿鐵、歐蕾、厚乳、醇奶等模糊詞彙營造鮮乳高價感，消費者花65到80元卻未必喝到純鮮乳",
            "queries": ["連鎖飲料便利商店及速食業之現場調製飲料標示規定 乳品 食藥署", "手搖飲 鮮奶茶 冰磚奶 濃縮乳 標示 消基會", "台灣 手搖飲 乳品 標示 新制 稽查"],
        },
    ],
    "consumer_pricing": [
        {
            "probe_query": "台灣 變相漲價 縮水式通膨 容量變少 消基會 公平會",
            "template_title": "價格沒漲卻偷少20克、餅乾盒打開剩半盒空氣？台灣超市「縮水式通膨」為何完全合法？日韓法早就強制貼警告了！",
            "short_hook": "沒漲價卻越吃越少？把消費者當盤子的縮水式通膨 回答我！",
            "contradiction": "南韓、法國、巴西已立法要求減量不減價必須於正面強制揭露，台灣業者卻能改包裝換條碼當新品上市規避漲價罵名",
            "queries": ["縮水式通膨 台灣 變相漲價 消基會", "減量不減價 韓國 法國 強制標示 法規", "台灣 物價 外食費 主計總處 漲幅 公平會"],
        },
        {
            "probe_query": "台灣 餐廳 服務費 10% 掃碼點餐 自己端 消保官",
            "template_title": "掃QR Code點餐、自己倒水收餐盤，結帳還要收10%服務費？這筆錢根本沒進店員口袋，台灣服務費到底服務了誰？",
            "short_hook": "掃碼點餐還要收10%服務費？這筆錢到底進了誰口袋 回答我！",
            "contradiction": "數位無人化點餐省下外場人力成本，結帳卻照收一成服務費且法規未強制分給第一線員工，實為低標價高結帳的拆分定價術",
            "queries": ["台灣 餐廳 10%服務費 掃碼點餐 消保官", "服務費 變相漲價 餐飲業 台灣 消基會", "餐飲業 服務費 勞工 薪資 稅務 規定 歐美 小費"],
        },
        {
            "probe_query": "台灣 外送平台 抽成 店內價 外送價 免運 訂閱 公平會",
            "template_title": "買了外送會員號稱免運，菜單單價卻比店內貴30%？平台抽成、店家轉嫁與「假免運真溢價」的三方算盤怎麼打的？",
            "short_hook": "訂外送免運卻多付三成菜單費？以為省運費結果被剝兩層皮！",
            "contradiction": "外送平台向餐飲業抽成逾30%，店家將成本灌入外送專屬菜單價，消費者付月費買免運卻在每道菜多付隱形溢價",
            "queries": ["台灣 外送平台 店內價 價差 消基會 調查", "外送 抽成 餐飲業 公平會 結合 壟斷", "外送 服務費 雜費 訂閱制 消保處"],
        },
        {
            "probe_query": "國際原料下跌 台灣 餐飲 麵包 漲價 不降價 僵固性 主計總處",
            "template_title": "國際小麥黃豆跌回幾年前，台灣麵包便當還在喊「原物料上漲」？為什麼台灣物價永遠只漲不跌？財報毛利率露餡了！",
            "short_hook": "國際原料大跌台灣店家還在喊原料漲？當大家不會查期貨報價嗎！",
            "contradiction": "大宗穀物與海運費自高點回落，但末端通路與連鎖餐飲利用資訊落差維持漲價敘事，呈現極端價格向下僵固性",
            "queries": ["國際小麥 黃豆 價格 下跌 台灣 麵包 餐飲 不降價", "主計總處 外食費 消費者物價指數 價格僵固性", "上市餐飲 食品廠 財報 毛利率 漲價 台灣"],
        },
    ],
    "wage_labor_stats": [
        {
            "probe_query": "台灣 經常性薪資 總薪資 年終獎金 主計總處 中位數 七成",
            "template_title": "主計總處喊平均月薪破6萬創歷史新高，為何近七成勞工領不到平均？拆解「總薪資」與「中位數」背後的統計魔術！",
            "short_hook": "政府說平均月薪破6萬創新高，為什麼快七成的人根本領不到？",
            "contradiction": "極少數半導體高分紅與年終拉高全體總薪資平均，但扣除物價CPI後的實質經常性薪資中位數卻讓近70%受僱者低於平均線",
            "queries": ["主計總處 經常性薪資 中位數 總薪資 低於平均 七成", "實質經常性薪資 CPI 外食 房租 台灣", "OECD 薪資中位數 勞動分配率 台灣 南韓"],
        },
        {
            "probe_query": "台灣 缺工 低薪 餐飲 旅宿 引進移工 勞動部 加薪",
            "template_title": "旅宿餐飲天天哭喊缺工活不下去，開出來的月薪卻只比最低工資多兩千？為什麼台灣老闆寧願吵著引進移工也不肯加薪？",
            "short_hook": "很會擋進口保護國產，遇到缺工卻馬上要引進便宜勞力？回答我！",
            "contradiction": "商品市場高喊保護本土拒絕低價競爭，勞動市場遇到缺工卻拒絕市場價格機制加薪留才，反而要求政策放寬移工配額壓住薪資錨點",
            "queries": ["台灣 旅宿業 餐飲業 缺工 薪資 勞動部 開放移工", "主計總處 空缺率 服務業 經常性薪資 台灣", "台灣 勞動分配率 GDP 企業盈餘 受僱人員報酬"],
        },
        {
            "probe_query": "台灣 護理師 缺人 離職 國考 門檻 護病比 衛福部",
            "template_title": "領執照的護理師有30萬人，醫院卻關床喊沒人？不改善血汗護病比與低薪，反而討論降低考照門檻，制度到底哪裡病了？",
            "short_hook": "30萬人有護理執照卻只有6成願執業！缺人竟然怪考試太難？",
            "contradiction": "台灣護理領照人數充足但執業率偏低，核心癥結在於輪班薪資與護病比惡化，部分政策卻試圖以擴大招生或放寬門檻填補流失率",
            "queries": ["台灣 護理師 執業率 離職 護病比 衛福部 統計", "護理國考 降低門檻 考選部 護理師公會 爭議", "醫院 關床 健保點值 護理師 薪資 台灣"],
        },
        {
            "probe_query": "台灣 生育率 全球墊底 高房價 低薪 少子化 預算 國發會",
            "template_title": "砸幾千億催生預算，台灣生育率卻跌破0.9全球墊底！一邊高房價低薪逼年輕人不敢生，一邊企業狂搞無人化，到底誰在急？",
            "short_hook": "砸幾千億催生結果生育率全球倒數第一！年輕人是不想生還是不敢生？",
            "contradiction": "少子化對策經費年年創高，但一次性津貼遠追不上房價所得比與托育工時壓力，制度補貼與真實養育成本嚴重脫節",
            "queries": ["台灣 總生育率 國發會 少子化對策計畫 預算 成效", "審計部 少子化 預算 檢討 房價 生育率 台灣", "南韓 台灣 生育率 房價所得比 工時 OECD"],
        },
    ],
    "industry_policy": [
        {
            "probe_query": "台灣 雞蛋 標示 產地 籠飼 平飼 洗選蛋 農業部",
            "template_title": "一盒雞蛋賣150元真的比較營養嗎？葉黃素蛋、初生蛋、動福蛋行銷名詞滿天飛，拆解高價機能蛋背後的成本與智商稅！",
            "short_hook": "一顆雞蛋貴三倍真的比較營養嗎？買高價蛋前先看懂這張表！",
            "contradiction": "葉黃素蛋、初生蛋、放牧蛋行銷名詞百花齊放，營養學實證差異、飼養空間規範與通路高毛利溢價卻少有人講清楚",
            "queries": ["台灣 雞蛋 籠飼 平飼 放牧 標示 農業部 指南", "機能蛋 葉黃素蛋 初生蛋 營養 差異 食藥署 消基會", "台灣 洗選蛋 價格 成本 通路 抽成"],
        },
        {
            "probe_query": "台灣 進口保健食品 關稅 30% iHerb 維他命 財政部 食藥署",
            "template_title": "同一瓶維他命台灣賣貴3倍！進口保健食品關稅高達30%世界罕見，卡關自用限量又擋電商，到底在保護國民健康還是保護暴利？",
            "short_hook": "同一罐保健品台灣貴三倍！30%超高關稅到底保護了誰 回答我！",
            "contradiction": "台灣錠劑膠囊狀食品進口關稅高達30%，遠高於日韓美歐，加上郵包限量與查驗門檻，導致國內保健品終端售價長期居高不下",
            "queries": ["台灣 保健食品 關稅 30% 財政部 經濟部 立法院", "錠劑 膠囊 進口關稅 日韓 歐美 比較 消基會", "台灣 保健食品 市場規模 毛利率 代工 定價"],
        },
        {
            "probe_query": "台灣 汽車 關稅 貨物稅 國產車 進口車 經濟部 財政部",
            "template_title": "保護國產車60年，結果車價比國外貴一倍、自製率還要政府出手救？拆解台灣「關稅＋貨物稅＋營業稅」連扒三層皮的稅制真相！",
            "short_hook": "買一台車被連課三層稅！保護國產車60年到底保護出什麼 回答我！",
            "contradiction": "進口關稅17.5%疊加25%~30%貨物稅與累進稅基計算，長期以高關稅保護組裝廠，消費者卻承受高車價與組裝自製率爭議",
            "queries": ["台灣 汽車 關稅 17.5% 貨物稅 完稅價格 財政部 經濟部", "國產車 自製率 新制 經濟部 產發署 車價", "台灣 進口車 國產車 價格 國際比較 立法院 檢討"],
        },
        {
            "probe_query": "台灣 電價 漲價 台電 虧損 綠電 躉購 經濟部 審計部",
            "template_title": "納稅錢撥補幾千億台電還是虧、民生電價繼續漲？說是國際燃料害的，為何國際煤氣跌回來了帳還是算不平？翻開審計部報告算總帳！",
            "short_hook": "撥補幾千億還要漲電價？翻開台電財報與審計部報告看錢去哪了！",
            "contradiction": "官方將虧損歸咎俄烏戰爭燃料飆漲與凍漲吸收，但燃料回落後購電結構成本與工業低電價補貼出口的交叉補貼爭議仍由全民承擔",
            "queries": ["台電 財報 虧損 撥補 電價 審議會 經濟部", "審計部 台電 購電 成本 燃料 檢討報告", "台灣 工業電價 住宅電價 OECD 出口 補貼"],
        },
    ],
    "macro_housing_policy": [
        {
            "probe_query": "台灣 社會住宅 包租代管 興建 開工 達成率 內政部 審計部",
            "template_title": "房子還沒蓋好、連包租代管都算進政績達標？拆解台灣「社會住宅達成數」的統計話術，為何社宅永遠追不上房價飆漲？",
            "short_hook": "還沒完工交屋就算社宅達標？看懂內政部達成率怎麼算出來的！",
            "contradiction": "官方社宅達成數將「規劃中、決標待開工」及民間既有房屋「包租代管」一併計入，與民眾實際可入住之新建社宅存量差距懸殊",
            "queries": ["內政部 國土管理署 社會住宅 興辦進度 既有 新建 包租代管", "審計部 社會住宅 達成率 完工 檢討", "台灣 社會住宅 存量 占比 OECD 南韓 新加坡 荷蘭"],
        },
        {
            "probe_query": "台灣 租金補貼 300億 房東 漲租 房價 新青安 內政部 央行",
            "template_title": "撒300億發租金補貼、推新青安寬限期，結果房租指數跟房價雙雙創歷史新高？拿納稅錢補貼租客，最後都進了誰的口袋？",
            "short_hook": "政府發租金補貼，房租指數卻創歷史新高？這筆錢到底補貼了誰！",
            "contradiction": "在供給受限且租屋黑市未透明化前提下，大規模需求端現金補貼與超長寬限期信貸被經濟學者與央行警示反而推升房價與租金地板",
            "queries": ["主計總處 房租指數 歷史新高 300億擴大租金補貼 內政部", "新青安 房價 央行 信用管制 寬限期 統計", "租金補貼 轉嫁 房東 租屋黑市 台灣 學術 檢討"],
        },
        {
            "probe_query": "經濟學人 台灣病 台幣 匯率 低估 低薪 高房價 央行 出口",
            "template_title": "人均GDP超車日韓，台灣人薪水購買力卻原地踏步？從《經濟學人》點名「台灣病」看壓低匯率、低薪高房價的財富轉移真相！",
            "short_hook": "人均GDP超車日韓為何你還是買不起房？一張表看懂匯率與台灣病！",
            "contradiction": "出口導向長期維持弱勢匯率與超額儲蓄，推高外匯存底與游資湧入不動產，導致企業出口獲利創高但受薪階級進口購買力與勞動分配率受壓抑",
            "queries": ["經濟學人 台灣病 台幣 匯率 央行 回應 大麥克指數", "台灣 人均GDP 勞動分配率 房價所得比 主計總處", "台灣 經常帳順差 超額儲蓄 不動產 放款 央行"],
        },
        {
            "probe_query": "台灣 吉尼係數 Gini 貧富差距 五等分位 資本利得 財政部 主計總處",
            "template_title": "官方統計台灣貧富差距比北歐還平均？主計總處「吉尼係數」沒告訴你的事：當股票房產暴利不計入，數據當然歲月靜好！",
            "short_hook": "台灣貧富差距竟然比歐美還小？揭開五等分位統計漏掉的富豪資產！",
            "contradiction": "家庭收支調查抽樣難以觸及頂層0.1%資產階級，且分離課稅與免稅證券房地資本利得未完整反映，致使五等分位倍數與財稅大數據落差極大",
            "queries": ["主計總處 家庭收支調查 吉尼係數 五等分位 財政部 綜所稅 二十等分位", "台灣 貧富差距 資本利得 證所稅 房地合一 統計盲點", "世界不平等報告 台灣 財富集中度 OECD Gini"],
        },
    ],
}


_STOP_ENTITIES = {
    "台灣", "臺灣", "政府", "今年", "明年", "今日", "今天", "近日", "最新", "曝光", "回應",
    "網友", "民眾", "專家", "學者", "業者", "官方", "問題", "真相", "報導", "新聞", "記者",
}


def _load_existing_channel_titles() -> list[str]:
    """Load ALL 300+ published @unicorn-roar Long & Short titles (no 60-item truncation!)."""
    titles: list[str] = []
    seen: set[str] = set()
    for fname in ("videos_zhtw.json", "shorts_zhtw.json", "videos_meta.json", "shorts_meta.json"):
        p = REFERENCE_DIR / fname
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            entries = data.get("entries", data if isinstance(data, list) else [])
            for e in entries:
                t = _CC.convert(str(e.get("title") or "").strip())
                if t and t not in seen:
                    seen.add(t)
                    titles.append(t)
        except Exception:
            pass
    return titles


def _load_local_produced_topics(runs_dir: Path | None = None) -> list[str]:
    """Load all topics & titles already produced in local `runs/` (including secondary brand subdirs) to prevent repeat episodes."""
    base = runs_dir if runs_dir is not None else RUNS_DIR
    produced: list[str] = []
    if not base.exists():
        return produced
    bp_files = sorted(base.glob("*/03_episode_blueprint.json")) + sorted(
        base.glob("*/*/03_episode_blueprint.json")
    )
    seen_paths: set[Path] = set()
    for bp_file in bp_files:
        rp = bp_file.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        try:
            d = json.loads(bp_file.read_text(encoding="utf-8"))
            for val in (
                d.get("topic"),
                d.get("long_video", {}).get("title"),
                d.get("short_video", {}).get("title"),
            ):
                if val:
                    produced.append(_CC.convert(str(val).strip()))
        except Exception:
            continue
    return produced


def _extract_meaningful_bigrams(text: str) -> set[str]:
    generic = {
        "台灣", "臺灣", "為何", "什麼", "怎麼", "到底", "還是", "真的", "可能", "背後",
        "問題", "真相", "標示", "規定", "規範", "標準", "政府", "業者", "消費", "費者",
    }
    clean = _CC.convert(text)
    grams = {clean[i : i + 2] for i in range(max(0, len(clean) - 1)) if re.fullmatch(r"[\u4e00-\u9fff]{2}", clean[i : i + 2])}
    return grams - generic


def _overlap_penalty(candidate_title: str, existing_titles: list[str], weight: float = 32.0) -> float:
    kws = _extract_meaningful_bigrams(candidate_title)
    if not kws:
        return 0.0
    max_sim = 0.0
    for ext in existing_titles:
        ext_kws = _extract_meaningful_bigrams(ext)
        if not ext_kws:
            continue
        inter = len(kws & ext_kws) / max(min(len(kws), len(ext_kws)), 1)
        if inter > max_sim:
            max_sim = inter
    return round(max_sim * weight, 2)


def _extract_anchor_entities(headlines: list[str]) -> list[str]:
    """Extract quoted product/policy names, regulator names, and concrete numbers from live headlines."""
    entities: list[str] = []
    for hl in headlines:
        hl_tw = _CC.convert(hl)
        # Quoted focal terms in Taiwanese news titles: 「...」 or 『...』
        for m in re.findall(r"[「『]([^」』]{2,14})[」』]", hl_tw):
            if m not in entities and m not in _STOP_ENTITIES:
                entities.append(m)
        # Concrete percentages, NTD amounts, or counts
        for m in re.findall(r"\d+(?:\.\d+)?(?:%|元|萬|億|倍|成|件|公升|克)", hl_tw):
            if m not in entities:
                entities.append(m)
        # Regulators & major institutions
        for org in (
            "食藥署", "農業部", "漁業署", "主計總處", "消基會", "公平會", "消保處",
            "勞動部", "內政部", "央行", "財政部", "經濟部", "衛福部", "審計部", "台電",
        ):
            if org in hl_tw and org not in entities:
                entities.append(org)
    return entities[:8]


def _discover_live_breaking_candidates(
    pillars: list[str],
    existing_titles: list[str],
    local_produced: list[str],
) -> list[TopicCandidate]:
    """Scan live Taiwan news streams to synthesize breaking-controversy @unicorn-roar candidates."""
    live_candidates: list[TopicCandidate] = []
    for pillar in pillars:
        probes = LIVE_CONTROVERSY_PROBES.get(pillar, [])
        for probe in probes:
            news_items = crawl_google_news_tw(probe["query"], max_items=5)
            if len(news_items) < 2:
                news_items = news_items + crawl_yahoo_tw_news_fulltext(probe["query"], max_items=4)
            if not news_items:
                continue

            # Pick the sharpest news item containing numbers, quotes, or controversy markers
            controversy_markers = (
                "漲", "貴", "標示", "不實", "挨轟", "爭議", "炸鍋", "離譜", "縮水",
                "低薪", "缺工", "補貼", "關稅", "社宅", "房價", "抽驗", "違規", "話術",
            )
            scored_items: list[tuple[int, dict[str, Any]]] = []
            for it in news_items:
                t = _CC.convert(str(it.get("title") or "").strip())
                if len(t) < 12:
                    continue
                hits = sum(2 for kw in controversy_markers if kw in t)
                if re.search(r"\d+", t):
                    hits += 3
                if "「" in t and "」" in t:
                    hits += 2
                scored_items.append((hits, it))

            # Skip or strip partisan political name-calling headlines so channel stays 100% non-partisan data-focused
            partisan_slang = ("萊爾", "塔綠班", "綠共", "小草", "青鳥", "藍白合", "罷免")
            scored_items = [x for x in scored_items if not any(ps in _CC.convert(x[1].get("title", "")) for ps in partisan_slang)]
            if not scored_items:
                continue
            scored_items.sort(key=lambda x: x[0], reverse=True)
            lead_hits, lead = scored_items[0]
            if lead_hits < 3:
                continue

            lead_title = re.sub(r"\s*[-｜|]\s*[^-｜|]+$", "", _CC.convert(lead["title"])).strip()
            lead_title = re.sub(r"^【[^】]+】\s*", "", lead_title).strip()
            headlines = [_CC.convert(x[1]["title"]) for x in scored_items[:4]]
            anchors = _extract_anchor_entities(headlines)

            # Cleanly trim lead_title only at natural clause boundaries if overly long (never mid-word or unclosed quote!)
            clean_lead = lead_title
            if len(clean_lead) > 34:
                clauses = [c.strip() for c in re.split(r"[！？!?｜|；;]", clean_lead) if len(c.strip()) >= 8]
                if clauses:
                    clean_lead = clauses[0]
                    if len(clauses) > 1 and len(clean_lead) + len(clauses[1]) <= 34:
                        clean_lead = f"{clean_lead}，{clauses[1]}"
            if clean_lead.count("「") > clean_lead.count("」"):
                clean_lead += "」"
            if clean_lead.count("『") > clean_lead.count("』"):
                clean_lead += "』"
            clean_lead = clean_lead.rstrip("，、：:！？!? ")

            angle_q = probe["angle"].split("？")[0].strip() + "？"
            proposed = f"{clean_lead}？{angle_q}"

            short_lead = clean_lead.split("，")[0][:18].rstrip("「『 ")
            if short_lead.count("「") > short_lead.count("」"):
                short_lead += "」"

            chan_pen = _overlap_penalty(proposed, existing_titles, weight=30.0)
            local_pen = _overlap_penalty(proposed, local_produced, weight=60.0)
            score = round(56.0 + min(lead_hits, 9) * 3.8 + len(headlines) * 4.2 - chan_pen - local_pen, 2)

            core_kw = " ".join(anchors[:3]) if anchors else clean_lead[:14]
            live_candidates.append(
                TopicCandidate(
                    pillar=pillar,
                    proposed_title=proposed,
                    short_hook_question=f"{short_lead}？背後的制度真相 回答我！",
                    core_contradiction=f"從近期台灣公開新聞事件「{lead_title}」切入，交叉比對官方統計、法規條文與市場實況背後的結構性落差",
                    search_queries=[
                        lead_title,
                        f"{core_kw} 台灣 法規 統計 回應",
                        probe["reg_query"],
                    ],
                    seed_headlines=headlines,
                    anchor_entities=anchors,
                    is_live_event=True,
                    score=score,
                )
            )
    return live_candidates


def discover_and_select_topic(
    pillar_filter: str | None = None,
    manual_topic: str | None = None,
    runs_dir: Path | None = None,
) -> tuple[TopicCandidate, list[TopicCandidate]]:
    """Autonomously probe live Taiwan controversies + 5-pillar matrix, deduplicate, and pick #1."""
    if manual_topic:
        clean_manual = _CC.convert(manual_topic.strip())
        cand = TopicCandidate(
            rank=1,
            pillar=pillar_filter or "custom",
            proposed_title=clean_manual,
            short_hook_question=f"{clean_manual[:18]}？真相到底是什麼 回答我！",
            core_contradiction=f"針對「{clean_manual}」的公開資訊、官方公文法規、財報數據與市場實況落差進行完整拆解",
            search_queries=[
                clean_manual,
                f"{clean_manual} 台灣 官方 法規 標示 統計",
                f"{clean_manual} 食藥署 主計總處 公平會 內政部 消基會",
            ],
            anchor_entities=_extract_anchor_entities([clean_manual]),
            is_live_event=True,
            score=100.0,
        )
        return cand, [cand]

    existing_titles = _load_existing_channel_titles()
    local_produced = _load_local_produced_topics(runs_dir=runs_dir)
    pillars = [pillar_filter] if (pillar_filter and pillar_filter in PILLAR_SEEDS) else list(ALL_PILLARS)

    candidates: list[TopicCandidate] = []

    # Track A: Live Breaking-Event Sniper
    candidates.extend(_discover_live_breaking_candidates(pillars, existing_titles, local_produced))

    # Track B: Expanded 5-Pillar Institutional Contradiction Seed Matrix
    for pillar in pillars:
        for seed in PILLAR_SEEDS[pillar]:
            live_news = crawl_google_news_tw(seed["probe_query"], max_items=5)
            headlines = [_CC.convert(n["title"]) for n in live_news]
            anchors = _extract_anchor_entities(headlines + [seed["template_title"]])
            reg_hits = sum(
                1
                for n in live_news
                for kw in (
                    "食藥署", "主計", "消基會", "公平會", "農業部", "消保", "法規",
                    "標示", "漲", "內政部", "央行", "勞動部", "審計部", "關稅", "補貼",
                )
                if kw in (n["title"] + n["excerpt"])
            )
            chan_penalty = _overlap_penalty(seed["template_title"], existing_titles, weight=30.0)
            local_penalty = _overlap_penalty(seed["template_title"], local_produced, weight=65.0)
            score = round(52.0 + len(live_news) * 5.8 + min(reg_hits, 8) * 3.8 - chan_penalty - local_penalty, 2)
            candidates.append(
                TopicCandidate(
                    pillar=pillar,
                    proposed_title=seed["template_title"],
                    short_hook_question=seed["short_hook"],
                    core_contradiction=seed["contradiction"],
                    search_queries=seed["queries"],
                    seed_headlines=headlines[:4],
                    anchor_entities=anchors,
                    is_live_event=False,
                    score=score,
                )
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    for idx, c in enumerate(candidates, 1):
        c.rank = idx
    return candidates[0], candidates
