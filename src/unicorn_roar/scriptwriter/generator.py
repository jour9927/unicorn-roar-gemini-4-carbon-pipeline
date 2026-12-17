"""V2 Distilled 6-Act + Showrunner-Polished Scriptwriter for 獨角獸那麼叫 (@unicorn-roar).

V2 Upgrades:
1. Powered by `unsloth/Qwen2.5-32B-Instruct-bnb-4bit` (32B parameters) on RTX PRO 6000.
2. Feeds full multi-paragraph crawled news & statutory text (`citation.paragraphs`) and strictly
   forbids inventing unverified numbers or contradictory regulations.
3. Choreographs 7 authentic @unicorn-roar visual scene modes:
   - `news_portal`        : Real Taiwanese news webpage + 3-beat punch-in zoom & red underline
   - `official_gov_doc`   : Formal ROC Government `函 / 公告` A4 document + 3-beat zoom & red underline
   - `gov_web_portal`     : Official `.gov.tw` ministry portal + 3-beat zoom & red underline
   - `product_comparison` : 2-beat split comparison card (`包裝宣稱 vs 實際真相` + red delta badge)
   - `netizen_comments`   : 3-beat progressive Taiwanese netizen comment wall
   - `kinetic_black`      : Multi-beat progressive `#000000` yellow/red math & scale-bar slam card
   - `ai_scene`           : Documentary photography / 24-step SDXL + 3-beat multi-crop fast cuts
4. Pass 8 (`showrunner_polish_pass`): Rewrites Long & Short titles and opening hooks to match
   @unicorn-roar's exact viral multi-question style and strips any textbook/AI phrasing.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

import httpx
from opencc import OpenCC
from pydantic import BaseModel, Field

_CC_ZHTW = OpenCC("s2twp")


_OPENCC_TYPO_FIXES = (
    ("還是隻", "還是只"),
    ("隻顧", "只顧"),
    ("隻看", "只看"),
    ("隻想", "只想"),
    ("隻能", "只能"),
    ("隻有", "只有"),
    ("隻是", "只是"),
    ("隻要", "只要"),
    ("隻好", "只好"),
    ("許可權", "權限"),
)


def _ensure_zhtw(val: Any) -> Any:
    if isinstance(val, str):
        s = _CC_ZHTW.convert(val)
        for bad, good in _OPENCC_TYPO_FIXES:
            s = s.replace(bad, good)
        return s
    if isinstance(val, list):
        return [_ensure_zhtw(x) for x in val]
    if isinstance(val, dict):
        return {k: _ensure_zhtw(v) for k, v in val.items()}
    return val

from unicorn_roar.config import (
    REPO_ROOT,
    get_b850_ssh_cmd,
    get_brand_runs_dir,
    get_runtime_endpoint_path,
    is_b850_host,
    load_channel_profile,
    load_project_env,
)
from unicorn_roar.discovery.topic_radar import TopicCandidate
from unicorn_roar.discovery.web_crawler import ResearchDossier
from unicorn_roar.remote.rtx6000_client import (
    RTX6000WorkerClient,
    RemoteWorkerEndpoint,
)
from unicorn_roar.scriptwriter.distiller import (
    SIX_ACT_SCHEMA,
    load_distilled_playbook,
    retrieve_act_exemplars,
)

VisualMode = Literal[
    "news_portal",
    "official_gov_doc",
    "gov_web_portal",
    "product_comparison",
    "netizen_comments",
    "kinetic_black",
    "ai_scene",
]


class KineticLine(BaseModel):
    text: str
    highlight: str = ""
    highlight_color: Literal["yellow", "red", "green"] = "yellow"


class ComparisonSpec(BaseModel):
    heading: str = ""
    left_title: str = "正面宣稱 / 表面標準"
    left_points: list[str] = Field(default_factory=list)
    right_title: str = "翻開背面 / 實際真相"
    right_points: list[str] = Field(default_factory=list)
    delta_badge: str = "關鍵落差"


class CommentItem(BaseModel):
    user: str = "@易天岐-tw"
    time: str = "2 天前"
    text: str = ""
    likes: int = 246


class SceneSpec(BaseModel):
    scene_id: str
    scene_mode: VisualMode
    voice_style: Literal["hook_question", "narrative_explain", "satire_punch", "short_energetic"] = "narrative_explain"
    narration: str
    trigger_meme: bool = False
    citation_id: str | None = None
    document_heading: str = ""
    document_paragraphs: list[str] = Field(default_factory=list)
    red_underline_quote: str = ""
    kinetic_lines: list[KineticLine] = Field(default_factory=list)
    comparison: ComparisonSpec | None = None
    comments: list[CommentItem] = Field(default_factory=list)
    image_prompt: str = ""
    wikimedia_query: str = ""


class LongVideoSpec(BaseModel):
    title: str
    seo_tags: list[str] = Field(default_factory=list)
    thumbnail_line1: str = ""
    thumbnail_line2: str = ""
    thumbnail_image_prompt: str = ""
    thumbnail_style: str = ""
    thumbnail_color_polarity: str = ""
    scenes: list[SceneSpec]


class ShortVideoSpec(BaseModel):
    title: str
    top_hook_line1: str
    top_hook_line2: str
    hook_line2_color: Literal["red", "yellow", "white"] = "red"
    hook_highlight_words: list[str] = Field(default_factory=list)
    scenes: list[SceneSpec]


class EpisodeBlueprint(BaseModel):
    topic: str
    pillar: str
    long_cjk_chars: int = 0
    short_cjk_chars: int = 0
    long_video: LongVideoSpec
    short_video: ShortVideoSpec
    long_description: str = ""
    short_description: str = ""


AI_CLICHE_REPLACEMENTS = [
    ("你知道嗎？", ""),
    ("你知道嗎，", ""),
    ("你可能會問，", "問題來了，"),
    ("真是讓人頭疼", "這才是最荒謬的地方"),
    ("消費者權益岌岌可危", "最後買單的永遠是消費者"),
    ("總結來說，", "說穿了，"),
    ("綜上所述，", "講白了，"),
    ("看看網友們怎麼評論這件事吧", "結果翻開新聞底下的留言"),
    ("真是各說各話", "風向完全搞錯重點"),
    ("這樣的情況是不是讓你覺得有點傻眼", "這就是水最深的地方"),
    ("其實這種情況並不少見", "而且這根本不是個案"),
    ("到底該如何解決這個問題呢", "那問題到底卡在哪裡？"),
    ("馬上點下方關聯正片看完整拆解！", "我就喜歡把這塊遮羞布撕下來放到檯面上講！"),
    ("點下方正片一次拆解給你看！", "這背後的算盤到底是誰在吃香喝辣？"),
    ("點擊下方關聯正片觀看完整拆解。", "把這塊遮羞布撕開，答案其實早就寫在檯面上了！"),
]

BASE_SYSTEM_PROMPT = """你是台灣百萬觀看級深度消費與制度拆解頻道「獨角獸那麼叫 (@unicorn-roar)」本尊總編劇。

### 絕對禁止違反之鐵律：
1. **100% 事實與數據忠誠度（緊咬公開來源，嚴禁捏造）**：
   - 所有引用的百分比、法規條文、金額、機構與日期，**必須完全來自下方提供的【爬蟲真實公開全文資料】**！禁止自行編造任何未出現在爬蟲資料裡的數字，**亦嚴禁點名任何未出現在爬蟲資料中的品牌或人名**！
   - **嚴禁當新聞播報員**：畫面已經貼出滿版新聞截圖與左上角來源浮水印，口播**絕對禁止每段開頭念「根據自由健康網報導」「根據UDN報導」這種播報員贅詞**！原片實測媒體贅詞率為 `0.0`——請直接切入事件與原話開刀（例如：「我只是把時間線排出來而已，怎麼越排越怪？8月才剛端出新制，業者馬上跳出來喊有雜音！」）。
2. **「1% 法律禁區留白」vs「99% 火力全開毒舌開嗆」（完美復刻原片冷面毒舌精髓）**：
   - **【1% 嚴守法律防彈邊界】**：
     • 除非爬蟲新聞明確記載「檢方起訴／法院判刑／主管機關開罰」，否則對特定現售品牌或廠商，**不直接斷言刑事「詐欺／詐騙集團／違法犯罪」**，而是用**疑問句＋雙向假設留白**（「不知道是上游出貨就這樣寫、通路照單全收，還是末端命名自己簡化了，不知道是哪一種，這得交給主管機關查核認定！」）；對受訪學者或政治人物先切割個人與政黨（「我不站隊也不針對個人，我們只看公開數據」），拆解價差時保留管銷成本邊界。
   - **【99% 火力全開當面開嗆區（絕不溫吞客氣！）】**：
     • 對**「護航洗地話術、官方自嗨大內宣口號、把基層小農／學生／消費者推出來當擋箭牌的公關套路、荒謬制度與定義權遊戲」**，必須火力開到 200% 冷面毒舌正面開嗆！
     • **必用原頻道三大殺招**：
       1. **第二人稱貼臉連環逼問**：「你們這些還在護航說『大家都知道那是行銷名稱』的人，你回答我！雞腿便當是雞腿、排骨便當是排骨，那把關鍵字拿掉是什麼意思？誰在跟你行銷名稱？」
       2. **時間線排排站公開處刑**：「我只是把時間線排出來而已，怎麼越排越怪？前腳才剛痛斥網路質疑是一派胡言，後腳賣場商品馬上反手一巴掌！」
       3. **殺人誅心常識類比與撕遮羞布**：「河馬是馬嗎？鯨魚是魚嗎？豬肉能為了好賣標成牛肉嗎？」「乳牛怕熱所以生乳貴，難道加工廠的機器比乳牛更怕熱嗎？」「不要一出事就把基層推出來擋，拿照顧弱勢當無敵星星、把特定群體當清庫存接盤俠！」「誰掌握定義權，誰就掌握割韭菜的權力！」
3. **零水詞、刀刀見骨的「獨角獸那麼叫」真跡口吻（嚴禁 AI 廢話、溫吞小編詞與突兀英文句）**：
   - **絕對禁止出現以下廢話水詞或突兀外文口頭禪**：「看看網友們怎麼評論這件事吧」「真是各說各話」「這樣的情況是不是讓你覺得有點傻眼」「其實這種情況並不少見」「希望能夠更加清楚地區分」「到底該如何解決這個問題呢」「你知道嗎？」「點下方正片一次拆解給你看」「Look at my eyes」。
   - **每一句都必須推進具體資訊、法規拆解、算術反差或毒舌反詰**！
4. **短促犀利的分鏡節奏與聲線情緒標記（每段 `narration` 嚴格控制在 65～95 字，句讀清晰）**：
   - `voice_style` 必須隨情緒精準切換（**嚴禁整集都填 `"narrative_explain"`**！）：
     • `"hook_question"`：開場反差提問、靈魂反詰、時間線質疑段落（占全片約 30%）。
     • `"satire_punch"`：毒舌吐槽護航仔、撕破遮羞布、荒謬類比打臉、鄉民炸鍋段落（占全片約 30%）。
     • `"narrative_explain"`：冷靜攤開法規條文、主計／財報算術拆解段落（占全片約 40%）。
   - **第 1 幕第 1 個場景必須設為 `"ai_scene"`**（實拍特寫動態畫面開場），絕不可在 0 秒放靜態網頁！
   - `"news_portal"`：真實新聞網站截圖 + 推進畫紅線（綁定 `citation_id` 與 12-22 字原句 `red_underline_quote`）。
   - `"official_gov_doc"`：全國法規資料庫／官方統計公報條文截圖 + 推進畫紅線。
   - `"product_comparison"`：公開資料核對表（官方口徑／表面宣稱 vs 實際法規／統計細項對照表）。
   - `"netizen_comments"`：YouTube 台灣網友滾動留言牆（填寫 **6 則**緊扣本集主題之超道地台灣鄉民酸辣留言，全片最多安排 2 次）。
   - `"kinetic_black"`：純黑底算式板（**`kinetic_lines` 只能寫純算式與數據對照**，嚴禁把口播長句貼上黑板！）。
   - `"ai_scene"`：實拍動態 B-roll 畫面（占全片約 40%，在 `wikimedia_query` 填寫精準紀錄片英文場景詞如 `"supermarket"`, `"factory"`, `"laboratory"`, `"money"`, `"apartment"`, `"construction"`, `"office"`；嚴禁填寫 `"bedroom"`, `"couple"`, `"party"` 等無關詞彙）。
5. 只輸出合法 JSON，不加任何額外文字。"""


def _build_brand_system_prompt(channel_name: str, channel_handle: str) -> str:
    if channel_name == "獨角獸那麼叫" and channel_handle == "@unicorn-roar":
        return BASE_SYSTEM_PROMPT
    return (
        BASE_SYSTEM_PROMPT.replace("獨角獸那麼叫 (@unicorn-roar)", f"{channel_name} ({channel_handle})")
        .replace("獨角獸那麼叫", channel_name)
    )


def _rebrand_text_if_needed(text: str, channel_name: str, channel_handle: str) -> str:
    if not text or channel_name == "獨角獸那麼叫":
        return text
    return (
        text.replace("獨角獸那麼叫", channel_name)
        .replace("@unicorn-roar", channel_handle)
        .replace("unicorn-roar", channel_handle.lstrip("@"))
    )


def _format_fulltext_sources(dossier: ResearchDossier) -> str:
    blocks = []
    for c in dossier.citations:
        body = "\n    ".join(c.paragraphs[:4]) if c.paragraphs else c.excerpt
        blocks.append(
            f"【{c.source_id}】機構/媒體：{c.publisher}｜日期：{c.published_date}｜標題：{c.title}\n"
            f"    內文實錄：{body}"
        )
    if dossier.background_notes:
        blocks.append("\n【制度與法規百科全文補充】：\n" + "\n".join(dossier.background_notes[:3]))
    return "\n\n".join(blocks)


_COVER_STYLE_BRIEFS: list[dict[str, str]] = [
    {
        "style_id": "overhead_macro_fullbleed",
        "style_desc_zh": "90度垂直俯拍滿版特寫（食材／實體物件鋪滿整個 16:9 畫面邊緣、冷白俐落不鏽鋼或瓷盤底色、零空白糊牆、零暖黃木桌）",
        "prompt_example_en": "Top-down 90-degree full-frame Taiwanese bento bowl or sizzling iron platter filling 100 percent of frame edge-to-edge on brushed stainless steel, glossy vivid red and emerald textures",
        "prompt_template_en": "Top-down 90-degree full-frame Taiwanese [topic physical object] filling 100 percent of frame edge-to-edge on cool stainless-steel or white tile surface, vivid high-contrast red green textures",
    },
    {
        "style_id": "cool_retail_shelf",
        "style_desc_zh": "冷白日光燈（6000K）台灣現場 35 度斜角紀實（超商冷藏櫃／無標容器貨架／無人商用不鏽鋼廚房出餐檯，主體落於中下 2/3 避開上方標題區，拒絕暖黃色偏）",
        "prompt_example_en": "35-degree oblique shot under cool-white 6000K fluorescent light in lower two-thirds of frame showing Taiwanese store shelf stocked with colorful unbranded cartons",
        "prompt_template_en": "35-degree oblique documentary shot under cool-white 6000K fluorescent light in lower two-thirds of frame showing [unbranded Taiwanese topic display or counter]",
    },
    {
        "style_id": "wide_taiwan_cityscape",
        "style_desc_zh": "24mm 超廣角深景深台灣城市地標／港口碼頭貨輪與紅起重機／山海天際線鳥瞰大景（晴空湛藍與翠綠山景，嚴禁貼臉拍灰黃水泥窗格牆）",
        "prompt_example_en": "Elevated wide-angle panorama of Taipei urban skyline or ocean container ship with red gantry cranes in sapphire harbor under vivid blue sky and emerald hills, 24mm f/8 deep focus",
        "prompt_template_en": "Elevated wide-angle Taiwanese panorama of [topic urban skyline, ocean vessel with port cranes, or infrastructure] under vivid blue sky and lush green hills, 24mm f/8 deep focus",
    },
    {
        "style_id": "candid_hands_action",
        "style_desc_zh": "現場手部動態抓拍（雙手與關鍵動作置於畫面中下 2/3 處、上方 1/3 為深色乾淨散景不擋大字；使用無標籤素面不鏽鋼壺／透明玻璃杯，裁切於肩膀以下不露臉）",
        "prompt_example_en": "Dynamic mid-action close-up in lower two-thirds of frame showing hands in black gloves pouring milk from unlabeled stainless-steel pitcher into plain clear glass cup of black pearls on stainless bar, dark clean upper background",
        "prompt_template_en": "Dynamic mid-action close-up in lower two-thirds of frame showing hands [performing concrete Taiwanese topic action with unlabeled plain utensils] over stainless counter, dark uncluttered upper background",
    },
    {
        "style_id": "dark_moody_contrast",
        "style_desc_zh": "暗場高反差冷峻紀實（深藍暮色高壓電塔與橘金萬家燈火／暗色展間無標車頭 LED 燈條／夜間工業設備冷青光影，保留深邃暗部戲劇張力）",
        "prompt_example_en": "Towering steel high-voltage transmission pylons silhouetted against deep cobalt-blue twilight sky above glowing amber Taiwanese city lights",
        "prompt_template_en": "Dramatic dark cobalt-blue twilight and glowing amber high-contrast documentary shot of [topic industrial, night-grid, or moody scene] with deep shadows",
    },
    {
        "style_id": "vivid_street_market",
        "style_desc_zh": "高飽和台灣街頭／傳統市場／側面機車外送箱撞色紀實（主體置於中下 2/3、側面視角絕對不拍機車車牌！鮮紅亮黃菜籃或敞開的桃紅亮綠外送保溫箱露出熱騰騰便當、濕潤柏油反光）",
        "prompt_example_en": "Side-angle street close-up in lower two-thirds of frame looking inside an open vibrant magenta and teal insulated delivery bag on scooter seat packed with steaming plain bento boxes over wet night asphalt, no license plate",
        "prompt_template_en": "Side-angle Taiwanese street documentary close-up in lower two-thirds of frame showing [topic street scene without license plates or signboards] with bold primary color contrast over wet asphalt",
    },
]

_PILLAR_PREFERRED_STYLES: dict[str, tuple[str, ...]] = {
    "food_labeling": ("overhead_macro_fullbleed", "cool_retail_shelf", "vivid_street_market", "candid_hands_action"),
    "consumer_pricing": ("candid_hands_action", "vivid_street_market", "overhead_macro_fullbleed", "cool_retail_shelf"),
    "wage_labor_stats": ("cool_retail_shelf", "candid_hands_action", "dark_moody_contrast", "vivid_street_market"),
    "industry_policy": ("dark_moody_contrast", "wide_taiwan_cityscape", "cool_retail_shelf", "vivid_street_market"),
    "macro_housing_policy": ("wide_taiwan_cityscape", "dark_moody_contrast", "cool_retail_shelf", "vivid_street_market"),
}

_COPY_RHYTHM_BRIEFS: list[tuple[str, str]] = [
    (
        "【極短直球超大字（每行 6～8 字、句中零空格）】讓字級放到最大直接重擊視覺",
        "薪水比日韓低 / 星巴克比日韓貴 ｜ 鮪魚罐頭不是鮪魚 / 現在終於能檢舉了?",
    ),
    (
        "【反諷對話打臉體】上行拋出荒謬說法問句（7～10字），下行以 `亂說!`、`答:` 或 `不!` 開頭反手拆穿",
        "台灣有126萬人低薪? / 亂說! 低薪是0人! ｜ 國際小麥跌 台灣卻能漲? / 答: 叫媒體喊原物料漲",
    ),
    (
        "【上短下長階梯不對稱】上行僅 5～7 字點名主角，下行 9～11 字揭露荒謬反轉（形成鮮明長短落差）",
        "中國甲醛白菜 / 意外照出台灣食安問題 ｜ 撒300億救租客 / 房租卻飆破歷史新高?",
    ),
    (
        "【犀利數字反差拷問（每行 8～10 字精煉連貫句）】直接把關鍵倍數／金額放進單一完整句，不硬切對稱空格",
        "全麥饅頭完全不含全麥 / 全麥吐司是糖漿染色? ｜ 買外送免運菜單貴30% / 這叫免運還是剝兩層皮?",
    ),
]


def _select_cover_creative_brief(candidate: TopicCandidate) -> dict[str, str]:
    """Rotate cover visual archetype, copy rhythm & color polarity against recent sibling runs."""
    import hashlib

    recent_styles: list[str] = []
    recent_polarities: list[str] = []
    try:
        runs_dir = get_brand_runs_dir()
        if runs_dir.is_dir():
            metas: list[tuple[float, dict[str, Any]]] = []
            for child in runs_dir.iterdir():
                if not child.is_dir():
                    continue
                mp = child / "output" / "thumbnail_meta.json"
                bp = child / "03_episode_blueprint.json"
                if mp.is_file():
                    d = json.loads(mp.read_text(encoding="utf-8"))
                    metas.append((mp.stat().st_mtime, d))
                elif bp.is_file():
                    d = json.loads(bp.read_text(encoding="utf-8"))
                    lv = d.get("long_video") or {}
                    if lv.get("thumbnail_style"):
                        metas.append(
                            (
                                bp.stat().st_mtime,
                                {
                                    "archetype": lv.get("thumbnail_style"),
                                    "color_polarity": lv.get("thumbnail_color_polarity") or "yellow_top",
                                },
                            )
                        )
            metas.sort(key=lambda t: t[0])
            recent_styles = [str(m[1].get("archetype") or "") for m in metas[-3:] if m[1].get("archetype")]
            recent_polarities = [str(m[1].get("color_polarity") or "yellow_top") for m in metas[-2:]]
    except Exception:
        pass

    h = int(hashlib.sha256(f"{candidate.pillar}:{candidate.proposed_title}".encode("utf-8")).hexdigest()[:8], 16)
    by_id = {b["style_id"]: b for b in _COVER_STYLE_BRIEFS}
    pref_ids = list(_PILLAR_PREFERRED_STYLES.get(candidate.pillar, tuple(by_id.keys())))
    for sid in by_id:
        if sid not in pref_ids:
            pref_ids.append(sid)

    chosen_id = pref_ids[h % len(pref_ids)]
    for offset in range(len(pref_ids)):
        cand_id = pref_ids[(h + offset) % len(pref_ids)]
        if cand_id not in recent_styles:
            chosen_id = cand_id
            break

    brief = dict(by_id[chosen_id])
    rhythm_zh, rhythm_ex = _COPY_RHYTHM_BRIEFS[(h + len(recent_styles)) % len(_COPY_RHYTHM_BRIEFS)]
    if "white_top" in recent_polarities:
        polarity = "yellow_top"
    elif len(recent_polarities) >= 2 and all(p == "yellow_top" for p in recent_polarities):
        polarity = "white_top"
    else:
        polarity = "white_top" if (h % 4 == 3) else "yellow_top"

    brief["copy_rhythm_zh"] = rhythm_zh
    brief["copy_example_zh"] = rhythm_ex
    brief["polarity"] = polarity
    return brief


def _build_six_act_passes(
    candidate: TopicCandidate,
    dossier: ResearchDossier,
    playbook: dict[str, Any],
    scale_factor: float = 0.82,
) -> list[dict[str, Any]]:
    profile = load_channel_profile()
    ch_name = profile["channel"]["name"]
    ch_handle = profile["channel"]["handle"]
    sys_prompt = _build_brand_system_prompt(ch_name, ch_handle)
    sources_txt = _format_fulltext_sources(dossier)
    gems = playbook.get("rhetorical_gems", {})
    gems_txt = "\n".join(
        f"• {cat}：" + " ／ ".join(f"「{g[:58]}」" for g in items[:3])
        for cat, items in gems.items()
    )

    # Mode choreography recommendations per Act so all 7 visual modes appear authentically
    act_visual_mix = [
        '必須包含 `"ai_scene"`, `"news_portal"`, `"netizen_comments"`, `"product_comparison"`',
        '必須包含 `"official_gov_doc"`, `"kinetic_black"`, `"gov_web_portal"`, `"ai_scene"`',
        '必須包含 `"product_comparison"`, `"news_portal"`, `"kinetic_black"`, `"ai_scene"`',
        '必須包含 `"gov_web_portal"`, `"product_comparison"`, `"news_portal"`, `"ai_scene"`',
        '必須包含 `"netizen_comments"`, `"kinetic_black"`, `"official_gov_doc"`, `"ai_scene"`',
        '必須包含 `"product_comparison"`, `"kinetic_black"`, `"ai_scene"`',
    ]

    passes: list[dict[str, Any]] = []
    for act_idx, act in enumerate(SIX_ACT_SCHEMA, 1):
        act_id = act["act_id"]
        target_chars = max(360, int(round(act["target_cjk_chars"] * scale_factor)))
        target_scenes = max(6, int(round((act["target_scenes"] + 1) * scale_factor)))
        exemplars = retrieve_act_exemplars(playbook, candidate.pillar, act_id, max_exemplars=2, max_chars_each=460)
        ex_block = "\n\n".join(
            f"【原片同幕真實逐字範本 {i+1}：《{ex['title'][:34]}》】\n「{ex['excerpt']}」"
            for i, ex in enumerate(exemplars)
        )

        live_event_ctx = ""
        if getattr(candidate, "seed_headlines", None):
            hl_lines = "\n".join(f"• {h}" for h in candidate.seed_headlines[:3])
            live_event_ctx = f"\n【當期觸發時事新聞錨點（請緊扣具體事件與數據切入，勿寫空泛通論）】：\n{hl_lines}\n"

        act_special_rule = ""
        if act_idx == 1:
            act_special_rule = (
                '\n- **鐵律：第 1 個場景 (`TEMP_1`) 必須是 `"scene_mode": "ai_scene"`**，'
                "且前兩句直接拋出具體價格、比例或官方統計反差反問（如「你生氣嗎？你先別急著生氣啊！」或「你沒聽錯！」）！"
            )
        elif act_idx == 5:
            act_special_rule = (
                "\n- **鐵律：本幕拆解護航話術時，必須自然融入頻道招牌「雙向假設留白／對事不對人」法律避險語法**（例如：「不知道是上游供應端就這樣寫、還是末端簡化了名稱，這得交給主管機關認定」或「我不站隊也不針對個人，我們只看公開數據本身」）！"
            )

        user_prompt = f"""請撰寫 13 分鐘正片的 **【{act['name']}】（第 {act_idx}/6 幕）**。

【本片總主題】：{candidate.proposed_title}
【核心制度矛盾】：{candidate.core_contradiction}{live_event_ctx}
【本幕敘事任務】：{act['role_guide']}
【本幕視覺分鏡要求】：{act_visual_mix[act_idx - 1]}{act_special_rule}

【頻道原片蒸餾語氣參考】：
{gems_txt}

{ex_block}

【爬蟲抓取之真實公開新聞與法規內文（所有數據與條文必須嚴格取自此處，禁止捏造數字）】：
{sources_txt}

【輸出規格】：
產出 **{target_scenes} 個短促快節奏場景**，每段 `narration` 寫 **70～95 個繁體中文字**（合計不少於 {target_chars} 字；嚴禁任何空洞水詞，每一句都要有具體數字、法條或邏輯推進！）。
嚴格輸出以下合法 JSON：
{{
  "scenes": [
    {{
      "scene_id": "TEMP_1",
      "scene_mode": "{"ai_scene" if act_idx == 1 else "news_portal"}",
      "voice_style": "{"hook_question" if act_idx == 1 else "narrative_explain"}",
      "narration": "70到95字刀刀見骨口播稿，零廢話直接拆解具體事實與算術反差...",
      "citation_id": "S1",
      "document_heading": "新聞或公文標題",
      "red_underline_quote": "擷取來源內文中要畫紅線的關鍵原句(12-22字)",
      "kinetic_lines": [{{"text": "580公升芥花油 + 20公升橄欖油 = 600公升", "highlight": "20公升橄欖油", "highlight_color": "yellow"}}, {{"text": "純橄欖油占比 = 3.3%", "highlight": "3.3%", "highlight_color": "red"}}],
      "comparison": {{"heading": "瓶身正面 vs 成分背面", "left_title": "正面大字宣稱", "left_points": ["義大利進口橄欖油", "深色玻璃瓶高價形象"], "right_title": "背面小字真相", "right_points": ["標示調合油（混入廉價油）", "純橄欖油比例極低"], "delta_badge": "價差逾 3 倍"}},
      "comments": [{{"user": "@易天岐-tw", "time": "2天前", "text": "道地台灣網友酸辣吐槽留言", "likes": 320}}],
      "image_prompt": "Photorealistic editorial close-up matching this scene, clean unbranded surface, no text, no letters",
      "wikimedia_query": "olive oil"
    }}
  ]
}}"""
        passes.append(
            {
                "id": act_id,
                "system": sys_prompt,
                "user": user_prompt,
                "min_cjk_chars": target_chars,
                "max_new_tokens": 3600,
                "temperature": 0.50,
                "inject_prior_summary": act_idx > 1,
            }
        )

    # Pass 7: Corresponding Traffic-Push Short (~120-150s, ~580 CJK chars)
    short_target_chars = min(620, max(420, int(round(580 * scale_factor))))
    all_short_exs = playbook.get("short_exemplars", [])
    preferred_sids = ("I6k7HQVNFqU", "VU4E81cpWVg", "0p9h-fymu3k")
    short_exs = [s for sid in preferred_sids for s in all_short_exs if s.get("id") == sid][:3] or all_short_exs[:2]
    short_ex_txt = "\n\n".join(
        f"【原片推流 Short 貼臉開嗆範本 {i+1}：《{sx['title'][:32]}》】\n"
        f"• 開場火氣：「{sx['full_text'][:220].replace(chr(10), '，')}…」\n"
        f"• 斷尾暴擊結尾：「…{sx['full_text'][-180:].replace(chr(10), '，')}」"
        for i, sx in enumerate(short_exs)
    )
    short_user = f"""請撰寫對應導流至上述長片的 **【9:16 貼臉開嗆 YouTube Short 腳本】（目標約 115～145 秒，總字數不少於 {short_target_chars} 字）**。

【對應長片主題】：{candidate.proposed_title}
【靈魂拷問方向】：{candidate.short_hook_question}

{short_ex_txt}

【爬蟲真實公開來源】：
{sources_txt}

【輸出規格（嚴格對標原片 7 支百萬級 Short 實測定律）】：
1. 產出 **6 個快節奏高火氣場景**（包含 `"ai_scene"`, `"news_portal"`, `"product_comparison"`, `"netizen_comments"`, `"kinetic_black"`），每段 `narration` 90～115 字，`voice_style` 優先使用 `"satire_punch"` 與 `"hook_question"`。
2. **高密度第二人稱當面對決（每千字至少 6 次第二人稱逼問）**：開頭與中段直接抓著護航說詞或表面假象連環逼問（如「你們這些說…的人，你回答我！」「拜託，誰在跟你…？不要一出事就把基層推出來擋！」），嚴禁念「根據某某媒體報導」或夾雜突兀英文句子！
3. **斷尾暴擊結尾（絕對禁止寫『點下方正片看拆解』等溫吞小編導流詞！）**：原頻道 Short 從不喊口號求點擊，最後一幕必須用一句**撕下遮羞布或點破誰在吃香喝辣的冷峻耳光直接斷尾**（如：「我就喜歡把這塊遮羞布撕下來放到檯面上講！」或「在你沒苦硬吃的時候，一定有人拿你吃苦的成果去吃香喝辣——這又會是誰呢？」），讓觀眾憋著一口氣自己點進關聯正片！
4. `top_hook_line1`（7-10字，亮黃色）與 `top_hook_line2`（6-10字，鮮紅色震撼短句，如「結果只有10%？」「遮羞布直接撕開！」）。
嚴格輸出合法 JSON：
{{
  "title": "犀利雙問句加驚嘆號 Short 標題 #標籤1 #標籤2 #回答我",
  "top_hook_line1": "7到10字醒目上半句",
  "top_hook_line2": "6到10字震撼下半句!",
  "hook_line2_color": "red",
  "hook_highlight_words": ["關鍵字"],
  "scenes": [ ... ]
}}"""
    passes.append(
        {
            "id": "short_promo_pass",
            "system": sys_prompt,
            "user": short_user,
            "min_cjk_chars": short_target_chars,
            "max_new_tokens": 3200,
            "temperature": 0.52,
            "inject_prior_summary": False,
        }
    )

    # Pass 8: Showrunner Viral Title & Anti-Homogenization Cover Critic Pass
    real_titles = [e["title"] for e in playbook.get("long_exemplars", [])[:8]]
    titles_ref = "\n".join(f"- {t}" for t in real_titles)
    cover_brief = _select_cover_creative_brief(candidate)
    critic_user = f"""請擔任「{ch_name} ({ch_handle})」頻道主理人，為本集正片與推流 Short 敲定最終【高點閱靈魂標題】、【正片 16:9 差異化封面雙行大字＋紀實底圖指令】與【Short 頂部雙行大字】。

【頻道真實 30萬～70萬觀看代表作標題風格參考】：
{titles_ref}

【本集主題】：{candidate.proposed_title}
【核心矛盾】：{candidate.core_contradiction}

【本集專屬封面防撞視覺與文案方向（務必嚴格採用，確保與前後集視覺完全拉開差異）】：
- 指定攝影鏡位與色調 `thumbnail_style`：`{cover_brief["style_id"]}` — {cover_brief["style_desc_zh"]}
- 指定底圖英文範例結構：{cover_brief["prompt_example_en"]}
- 指定雙行大字節奏：{cover_brief["copy_rhythm_zh"]}（真跡範例：`{cover_brief["copy_example_zh"]}`）
- 指定配色極性 `thumbnail_color_polarity`：`{cover_brief["polarity"]}`

請注意原片標題與正片封面鐵律：
- 正片標題：長度 38～62 字，由 **2～3 個連續犀利反問句** 組成，直接點出具體數字／制度矛盾／業界話術，絕不用「淺談」「價格遊戲」「大解密」這種平庸詞！
- 正片 16:9 封面雙行大字（`thumbnail_line1` + `thumbnail_line2`）：
  - 語意必須 **100% 完整不斷句**，問號／驚嘆號／冒號統一用半形 `?` / `!` / `:`，嚴禁逗號！
  - **嚴禁每集都寫成「6字 空格 6字」的等長對仗模板**！請嚴格依照上方【指定雙行大字節奏】寫出極短直球句（6～8字無空格）、上短下長階梯句，或 `亂說!` / `答:` / `不!` 反諷對話句！
- 正片封面底圖英文攝影指令 `thumbnail_image_prompt`（控制在 32 個英文單字以內，精準俐落）：
  - 嚴格依照上方 `{cover_brief["style_id"]}` 的鏡位視角與色溫描寫與本集議題直接扣合的**具體台灣現場畫面**，特寫與手部動作務必指定 `in lower two-thirds of frame` 以免被上方雙行大字遮擋！
  - **嚴禁千篇一律寫 `wooden counter / wooden dining table / warm soft blurred bokeh`（禁止暖黃木桌商業擺拍）**，嚴禁把餐具鍋碗與硬幣鈔票混在同一句導致 AI 畫出「碗裝硬幣」，也嚴禁把勞工題畫成甜點麵包！
  - 嚴禁出現任何文字字母、瓶罐貼紙標籤（務必寫 `unlabeled plain`）、機車車牌（拍車輛一律側面視角 `side-angle, no license plate`）、招牌字、浮水印或正臉看鏡頭的人像！
- Short 頂部滿版雙行大字 `top_hook_line1`（8～12字，亮黃色）+ `top_hook_line2`（8～12字，鮮紅色震撼反轉句）。

請只輸出合法 JSON：
{{
  "long_title": "40-62字{ch_name}真跡級正片標題",
  "seo_tags": ["關鍵字1", "關鍵字2", "關鍵字3", "關鍵字4", "關鍵字5", "關鍵字6"],
  "thumbnail_style": "{cover_brief["style_id"]}",
  "thumbnail_color_polarity": "{cover_brief["polarity"]}",
  "thumbnail_line1": "符合本集指定大字節奏的第一行完整短句",
  "thumbnail_line2": "符合本集指定大字節奏的第二行反轉重擊?",
  "thumbnail_image_prompt": "{cover_brief["prompt_template_en"]}",
  "short_title": "犀利問句 Short 標題 #標籤1 #標籤2 #{ch_name}",
  "top_hook_line1": "7-9字第一行亮黃大字",
  "top_hook_line2": "6-9字第二行鮮紅重擊大字",
  "hook_line2_color": "red"
}}"""
    passes.append(
        {
            "id": "showrunner_critic_pass",
            "system": sys_prompt,
            "user": critic_user,
            "min_cjk_chars": 0,
            "max_new_tokens": 800,
            "temperature": 0.55,
            "inject_prior_summary": False,
        }
    )
    return passes


def _extract_json_dict(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        s = cleaned.find("{")
        e = cleaned.rfind("}")
        if s != -1 and e != -1 and e > s:
            cleaned = cleaned[s : e + 1]
    return json.loads(cleaned)


def _find_agy_bin() -> str | None:
    load_project_env()
    env_bin = os.environ.get("UNICORN_AGY_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("agy.real", "agy"):
        found = shutil.which(name)
        if found:
            return found
        candidate = Path.home() / ".local" / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return None


def _should_route_agy_to_b850() -> bool:
    """When invoked from non-B850 host (e.g. alan-hub), route `agy` CLI to B850M primary first."""
    if is_b850_host():
        return False
    if os.environ.get("UNICORN_FORCE_LOCAL", "").strip() == "1":
        return False
    if os.environ.get("UNICORN_FORCE_LOCAL_AGY", "").strip() == "1":
        return False
    return True


def _call_agy_hydrogen_on_b850(
    model_id: str,
    full_prompt: str,
    timeout: float = 300.0,
) -> tuple[int, str, str]:
    """Execute `agy` CLI natively on B850M over Tailscale SSH via JSON stdin (zero shell-quoting hazard)."""
    remote_py = (
        "import json, os, pathlib, shutil, subprocess, sys, tempfile; "
        "payload = json.load(sys.stdin); "
        "lb = str(pathlib.Path.home() / '.local' / 'bin'); "
        "os.environ['PATH'] = lb + ':' + os.environ.get('PATH', ''); "
        "agy = shutil.which('agy.real') or shutil.which('agy') or (lb + '/agy'); "
        "td = tempfile.mkdtemp(prefix='unicorn_agy_h4_'); "
        "p = subprocess.run([agy, '--model', payload['model'], '--disable-slash-commands', "
        "'--output-format', 'text', '-p', payload['prompt']], cwd=td, text=True, capture_output=True); "
        "shutil.rmtree(td, ignore_errors=True); "
        "sys.stdout.write(p.stdout); sys.stderr.write(p.stderr); sys.exit(p.returncode)"
    )
    payload = json.dumps({"model": model_id, "prompt": full_prompt}, ensure_ascii=False)
    cmd = [*get_b850_ssh_cmd(), f"python3 -c {json.dumps(remote_py)}"]
    proc = subprocess.run(
        cmd,
        input=payload,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _call_agy_hydrogen(
    agy_bin: str | None,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    empty_cwd: Path,
    timeout: float = 300.0,
    max_retries: int = 4,
) -> str:
    import time

    full_prompt = (
        "【純文字直出模式：嚴禁呼叫任何工具、嚴禁讀寫檔案或執行指令，請直接依據下方完整資料只輸出合法 JSON 物件，不加任何前言後語】\n\n"
        f"{system_prompt}\n\n{user_prompt}"
    )
    route_b850 = _should_route_agy_to_b850()
    last_err = ""
    for attempt in range(1, max_retries + 1):
        if route_b850:
            try:
                rc, out, err = _call_agy_hydrogen_on_b850(model_id, full_prompt, timeout=timeout)
                if rc == 0 and out.strip():
                    return out.strip()
                last_err = f"[b850 agy rc={rc}] {(err or out or '')[-600:]}"
            except Exception as exc:
                last_err = f"[b850 ssh exc] {exc}"
            if attempt < max_retries:
                time.sleep(2.5 * attempt)
                continue
            # Only fall back to local agy if B850M was unreachable after retries and local agy exists
            if not agy_bin:
                break

        if not agy_bin:
            raise FileNotFoundError("agy CLI not found locally and B850M agy dispatch failed")
        proc = subprocess.run(
            [
                agy_bin,
                "--model",
                model_id,
                "--disable-slash-commands",
                "--output-format",
                "text",
                "-p",
                full_prompt,
            ],
            cwd=str(empty_cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        last_err = (proc.stderr or proc.stdout or "")[-600:]
        if attempt < max_retries:
            time.sleep(2.5 * attempt)
    raise RuntimeError(f"agy ({model_id}) failed after {max_retries} attempts: {last_err}")


def _execute_passes_gemini4_hydrogen(
    passes: list[dict[str, Any]],
    run_dir: Path,
    model_id: str | None = None,
) -> list[dict[str, str]]:
    """Primary Scriptwriter Engine: Google DeepMind Gemini 4 Hydrogen (`gemini-4-hydrogen-high`) via B850M `agy` CLI."""
    agy_bin = _find_agy_bin()
    if not agy_bin and not _should_route_agy_to_b850():
        raise FileNotFoundError("agy CLI not found for Gemini 4 Hydrogen")

    target_model = model_id or os.environ.get("UNICORN_LLM_MODEL", "gemini-4-hydrogen-high")
    results: list[dict[str, str]] = []
    prior_narrations: list[str] = []
    global_ngrams: list[set[str]] = []

    partial_out = run_dir / "temp" / "llm_passes_partial.json"
    partial_out.parent.mkdir(parents=True, exist_ok=True)
    completed_by_id: dict[str, str] = {}
    if partial_out.exists():
        try:
            for item in json.loads(partial_out.read_text(encoding="utf-8")).get("passes", []):
                completed_by_id[item["id"]] = item["content"]
        except Exception:
            completed_by_id = {}

    with tempfile.TemporaryDirectory(prefix="unicorn_agy_h4_") as tmp_cwd_str:
        empty_cwd = Path(tmp_cwd_str)
        for idx, p in enumerate(passes, 1):
            pid = p["id"]
            min_cjk = int(p.get("min_cjk_chars", 0))
            is_short_pass = pid == "short_promo_pass"

            if pid in completed_by_id:
                cached_raw = completed_by_id[pid]
                results.append({"id": pid, "content": cached_raw})
                if min_cjk > 0 and not is_short_pass:
                    try:
                        for sc in _extract_json_dict(cached_raw).get("scenes", []):
                            nar_s = str(sc.get("narration") or "").strip()
                            if len(nar_s) >= 16:
                                prior_narrations.append(nar_s[:75])
                    except Exception:
                        pass
                print(f"  [Gemini 4 Hydrogen {idx}/{len(passes)}] {pid} (resumed) ✓", flush=True)
                continue

            anti_repeat = ""
            if prior_narrations and p.get("inject_prior_summary", True):
                anti_repeat = (
                    "\n\n【前序幕次已完整寫出之口播內容（本幕必須嚴密銜接脈絡往更深一層推進，絕對禁止重複講過的案例細節、數字句型或結論）】：\n"
                    + "\n".join(f"- {ln}" for ln in prior_narrations[-12:])
                )

            user_msg = p["user"] + anti_repeat
            raw = _call_agy_hydrogen(agy_bin, target_model, p["system"], user_msg, empty_cwd)

            if min_cjk > 0:
                try:
                    parsed_obj = _extract_json_dict(raw)
                except Exception:
                    raw = _call_agy_hydrogen(
                        agy_bin,
                        target_model,
                        p["system"],
                        user_msg + "\n\n請嚴格只輸出 `{...}` 合法閉合 JSON 物件，不要加任何說明文字。",
                        empty_cwd,
                    )
                    parsed_obj = _extract_json_dict(raw)

                for _ in range(2):
                    scenes = parsed_obj.get("scenes", [])
                    nar_text = "".join(str(sc.get("narration") or "") for sc in scenes)
                    cjk_len = len(re.findall(r"[\u4e00-\u9fff]", nar_text))
                    if cjk_len >= min_cjk:
                        break
                    deficit = min_cjk - cjk_len
                    extra_n = max(2, min(4, (deficit // 85) + 1))
                    so_far_json = json.dumps({"scenes": scenes}, ensure_ascii=False)
                    cont_user = (
                        f"{user_msg}\n\n【目前已產出場景】：\n{so_far_json}\n\n"
                        f"目前本幕有效中文字數為 {cjk_len} 字，距離目標 {min_cjk} 字還差 {deficit} 字。"
                        f"請緊接最後一段，引用爬蟲資料中尚未展開的其他具體數據、法條細節或通路實況，"
                        f"**只輸出新增的 {extra_n} 個全新場景**（嚴禁重複上述任何句子），格式 `{{\"scenes\": [...]}}`。"
                    )
                    cont_raw = _call_agy_hydrogen(agy_bin, target_model, p["system"], cont_user, empty_cwd)
                    try:
                        cont_obj = _extract_json_dict(cont_raw)
                        if cont_obj.get("scenes"):
                            parsed_obj["scenes"] = scenes + cont_obj["scenes"]
                    except Exception:
                        break

                if not is_short_pass:
                    for sc in parsed_obj.get("scenes", []):
                        nar_s = str(sc.get("narration") or "").strip()
                        if len(nar_s) >= 16:
                            prior_narrations.append(nar_s[:75])
                            cjk_s = "".join(re.findall(r"[\u4e00-\u9fff0-9]", nar_s))
                            global_ngrams.append({cjk_s[k : k + 5] for k in range(max(1, len(cjk_s) - 4))})

                raw = json.dumps(parsed_obj, ensure_ascii=False)

            results.append({"id": p["id"], "content": raw})
            partial_out.write_text(
                json.dumps({"ok": True, "model": target_model, "passes": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"  [Gemini 4 Hydrogen {idx}/{len(passes)}] {pid} ✓", flush=True)

    local_out = run_dir / "temp" / "llm_passes_out.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(
        json.dumps({"ok": True, "model": target_model, "passes": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results


def _execute_passes_rtx6000(passes: list[dict[str, Any]], run_dir: Path) -> list[dict[str, str]]:
    ep = RemoteWorkerEndpoint.from_file(get_runtime_endpoint_path())
    if not ep:
        raise RuntimeError("No RTX PRO 6000 endpoint configured")
    client = RTX6000WorkerClient(ep)
    req_payload = {"model": "unsloth/Qwen2.5-32B-Instruct-bnb-4bit", "passes": passes}
    local_req = run_dir / "temp" / "llm_passes_req.json"
    local_req.parent.mkdir(parents=True, exist_ok=True)
    local_req.write_text(json.dumps(req_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    remote_job_dir = f"runs/{run_dir.name}"
    client.upload_file(REPO_ROOT / "scripts/rtx6000_gpu_engine.py", "scripts/rtx6000_gpu_engine.py")
    client.upload_file(local_req, f"{remote_job_dir}/llm_passes_req.json")
    jid = client.submit_job(
        f".venv/bin/python scripts/rtx6000_gpu_engine.py --task llm_generate "
        f"--req {remote_job_dir}/llm_passes_req.json --out {remote_job_dir}/llm_passes_out.json",
        job_id=f"llm32b_{run_dir.name}",
    )
    info = client.wait_job(jid, poll_interval=4.0, timeout=1800.0)
    if info.get("rc") != 0:
        raise RuntimeError(f"RTX6000 32B LLM job failed: {info.get('log_tail', '')[-1800:]}")
    local_out = run_dir / "temp" / "llm_passes_out.json"
    client.download_file(f"{remote_job_dir}/llm_passes_out.json", local_out)
    return json.loads(local_out.read_text(encoding="utf-8"))["passes"]


def _execute_passes_local_or_api(passes: list[dict[str, Any]], run_dir: Path) -> list[dict[str, str]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    api_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    results: list[dict[str, str]] = []
    for p in passes:
        if api_key:
            with httpx.Client(timeout=180.0) as client:
                r = client.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": os.environ.get("OPENAI_MODEL", "gpt-4o"),
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": p["system"]},
                            {"role": "user", "content": p["user"]},
                        ],
                    },
                )
                r.raise_for_status()
                raw = r.json()["choices"][0]["message"]["content"]
        else:
            with httpx.Client(timeout=360.0) as client:
                r = client.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": "qwen3:8b",
                        "stream": False,
                        "think": False,
                        "format": "json",
                        "messages": [
                            {"role": "system", "content": p["system"]},
                            {"role": "user", "content": p["user"]},
                        ],
                        "options": {"temperature": 0.5, "num_ctx": 8192, "num_predict": 2800},
                    },
                )
                r.raise_for_status()
                raw = r.json()["message"]["content"]
        results.append({"id": p["id"], "content": raw})
    local_out = run_dir / "temp" / "llm_passes_out.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps({"ok": True, "passes": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def _strip_ai_cliches(text: str) -> str:
    out = _CC_ZHTW.convert(text)
    for bad, rep in AI_CLICHE_REPLACEMENTS:
        out = out.replace(bad, rep)
    out = re.sub(r"[，,。！？!?\s]*[Ll]ook\s+at\s+my\s+eyes[！!。？?\s]*", "！", out)
    # Strip robotic newsreader website attributions (on-screen DOM already shows the news masthead!)
    out = re.sub(
        r"根據(?:Yahoo奇摩新聞|Yahoo新聞|自由健康網|UDN|聯合新聞網|ETtoday健康雲|ETtoday新聞雲|TVBS健康2\.0|TVBS新聞網)(?:[與跟及][A-Za-z\u4e00-\u9fff\.0-9]{2,9})?的?報導[，,]?",
        "",
        out,
    )
    return re.sub(r"\s+", " ", out).strip()


# Unhedged criminal/defamatory overstatements -> sharp @unicorn-roar legally-protected commentary
_UNHEDGED_DEFAMATION_REWRITES: list[tuple[str, str]] = [
    (r"這根本就是詐騙集團", "這種資訊落差難怪讓消費者覺得被當成盤子"),
    (r"根本是詐騙集團", "簡直把資訊不對稱玩到極致"),
    (r"蓄意詐欺消費者", "讓消費者在資訊不對稱下產生嚴重誤認"),
    (r"故意詐欺消費者", "在命名與標示上極易造成消費者混淆"),
    (r"無良黑心廠商故意騙錢", "部分業者靠著標示模糊地帶賺取認知價差"),
    (r"黑心無良業者騙錢", "靠著法規擦邊球賺取價差"),
    (r"絕對是違法犯罪", "究竟有沒有踩到法規紅線，應交由主管機關查核認定"),
    (r"百分之百違法詐欺", "究竟是否構成標示不實，應由主管機關依個案調查認定"),
]


def enforce_spoken_legal_guardrails(text: str, dossier: ResearchDossier) -> str:
    """Ensure spoken narration retains @unicorn-roar's bite while eliminating unhedged criminal defamation."""
    out = _strip_ai_cliches(text)
    for pat, rep in _UNHEDGED_DEFAMATION_REWRITES:
        out = re.sub(pat, rep, out)

    # If the crawled dossier contains NO judicial indictment/prosecution record, soften raw "詐騙/詐欺罪" claims
    dossier_corpus = " ".join(
        f"{c.title} {c.excerpt} {' '.join(c.paragraphs[:2])}" for c in dossier.citations
    )
    has_judicial_action = any(kw in dossier_corpus for kw in ("起訴", "判刑", "檢方", "檢調", "移送", "攙偽假冒"))
    if not has_judicial_action:
        out = re.sub(r"(?<!被控)(?<!涉及)惡意詐騙", "玩弄文字遊戲", out)
        out = re.sub(r"(?<!被控)(?<!涉及)刑事詐欺", "標示混淆爭議", out)
    return re.sub(r"\s+", " ", out).strip()


def _sanitize_scene_list(
    raw_scenes: list[dict[str, Any]],
    prefix: str,
    dossier: ResearchDossier,
    is_short: bool = False,
) -> list[dict[str, Any]]:
    valid_modes = {
        "news_portal",
        "official_gov_doc",
        "gov_web_portal",
        "product_comparison",
        "netizen_comments",
        "kinetic_black",
        "ai_scene",
    }
    valid_voices = {"hook_question", "narrative_explain", "satire_punch", "short_energetic"}
    valid_ids = {c.source_id: c for c in dossier.citations}
    cite_keys = list(valid_ids.keys())

    cleaned: list[dict[str, Any]] = []
    seen_ngrams_list: list[set[str]] = []
    for raw_sc in raw_scenes:
        sc = dict(raw_sc)
        nar = enforce_spoken_legal_guardrails(str(sc.get("narration") or ""), dossier)
        if len(nar) < 14:
            continue
        cjk_only = "".join(re.findall(r"[\u4e00-\u9fff0-9]", nar))
        ngrams = {cjk_only[k : k + 5] for k in range(max(1, len(cjk_only) - 4))}
        if any(
            len(ngrams & prev) / max(1, min(len(ngrams), len(prev))) > 0.50
            for prev in seen_ngrams_list
        ):
            continue
        seen_ngrams_list.append(ngrams)
        idx = len(cleaned) + 1
        sc["scene_id"] = f"{prefix}{idx:02d}"
        sc["narration"] = nar

        raw_mode = str(sc.get("scene_mode") or "ai_scene").lower().strip()
        if raw_mode == "evidence_doc":
            raw_mode = "official_gov_doc" if idx % 2 == 0 else "news_portal"
        if raw_mode not in valid_modes:
            if "gov" in raw_mode or "doc" in raw_mode or "law" in raw_mode:
                raw_mode = "official_gov_doc"
            elif "portal" in raw_mode:
                raw_mode = "gov_web_portal"
            elif "news" in raw_mode or "evidence" in raw_mode:
                raw_mode = "news_portal"
            elif "comp" in raw_mode or "vs" in raw_mode:
                raw_mode = "product_comparison"
            elif "comment" in raw_mode or "netizen" in raw_mode:
                raw_mode = "netizen_comments"
            elif "kinetic" in raw_mode or "black" in raw_mode or "math" in raw_mode:
                raw_mode = "kinetic_black"
            else:
                raw_mode = "ai_scene"

        # Scene 1 MUST ALWAYS open with live moving B-roll (`ai_scene`), NEVER a static card!
        comment_count_so_far = sum(1 for x in cleaned if x["scene_mode"] == "netizen_comments")
        max_comments_allowed = 1 if is_short else 2
        if idx == 1:
            raw_mode = "ai_scene"
        elif raw_mode == "netizen_comments" and comment_count_so_far >= max_comments_allowed:
            raw_mode = "ai_scene"
        elif is_short and raw_mode == "product_comparison":
            # In 9:16 Shorts, prefer punchy `#000000` math boards or live B-roll over dense multi-column tables!
            raw_mode = "kinetic_black" if idx % 2 == 0 else "ai_scene"
        elif cleaned and raw_mode == cleaned[-1]["scene_mode"] and raw_mode != "ai_scene":
            raw_mode = "ai_scene"
        elif (
            raw_mode == "ai_scene"
            and len(cleaned) >= (2 if is_short else 3)
            and all(prev_sc["scene_mode"] == "ai_scene" for prev_sc in cleaned[-(2 if is_short else 3) :])
        ):
            cycle_modes = ["news_portal", "kinetic_black", "official_gov_doc", "product_comparison"]
            raw_mode = cycle_modes[(idx - 1) % len(cycle_modes)]
        sc["scene_mode"] = raw_mode

        # Trigger authentic reaction meme cutaway selectively (3-4 times per 13-min Long episode, max 1 in Short!)
        roast_triggers = (
            "生氣", "離譜", "水深", "回答我", "好樣的", "醒醒", "一巴掌", "遮羞布",
            "割韭菜", "盤子", "無敵星星", "接盤", "呆丸", "一派胡言", "誰在跟你", "憑什麼",
        )
        has_roast = any(k in nar for k in roast_triggers)
        has_question = ("？" in nar or "?" in nar)
        meme_count_so_far = sum(1 for x in cleaned if x.get("trigger_meme"))
        max_memes_allowed = 1 if is_short else 4
        prev_had_meme = any(x.get("trigger_meme") for x in cleaned[-4:])

        sc["trigger_meme"] = bool(
            meme_count_so_far < max_memes_allowed
            and not prev_had_meme
            and (idx == 1 or (raw_mode == "ai_scene" and has_roast))
        )

        # Empirical @unicorn-roar voice routing:
        raw_vs = str(sc.get("voice_style") or "").lower().strip()
        if idx == 1:
            sc["voice_style"] = "hook_question"
        elif has_roast or raw_mode == "netizen_comments" or any(w in raw_vs for w in ("satire", "punch", "irony", "roar")):
            sc["voice_style"] = "satire_punch"
        elif has_question and (raw_vs in ("hook_question", "narrative_explain", "") or idx % 3 == 0):
            sc["voice_style"] = "hook_question"
        elif is_short:
            sc["voice_style"] = "satire_punch" if ("！" in nar or "!" in nar) else "short_energetic"
        elif raw_vs in valid_voices:
            sc["voice_style"] = raw_vs
        else:
            sc["voice_style"] = "narrative_explain"

        cid = sc.get("citation_id")
        if cid not in valid_ids:
            cid = cite_keys[(idx - 1) % len(cite_keys)] if cite_keys else None
        sc["citation_id"] = cid
        cite = valid_ids.get(cid) if cid else None

        for str_field in ("document_heading", "red_underline_quote", "image_prompt", "wikimedia_query"):
            val = sc.get(str_field)
            sc[str_field] = str(val).strip() if isinstance(val, (str, int, float)) else ""

        # Bind ONLY REAL crawled multi-paragraph text to news/gov cards (NEVER inject narrator's first-person script!)
        if raw_mode in ("news_portal", "official_gov_doc", "gov_web_portal"):
            if cite:
                if not sc["document_heading"]:
                    sc["document_heading"] = cite.title
                real_paras = list(cite.paragraphs[:4]) if cite.paragraphs else [cite.excerpt]
                if len(real_paras) == 1 and cite.excerpt and cite.excerpt not in real_paras:
                    real_paras.append(cite.excerpt)
                sc["document_paragraphs"] = real_paras
                if not sc["red_underline_quote"]:
                    sc["red_underline_quote"] = real_paras[0][:20]
            else:
                sc["document_paragraphs"] = [sc["document_heading"] or dossier.topic]
        else:
            sc["document_paragraphs"] = []

        # Normalize `kinetic_lines`
        if raw_mode != "kinetic_black":
            sc["kinetic_lines"] = []
        else:
            kls = sc.get("kinetic_lines")
            norm_kls: list[dict[str, str]] = []
            if isinstance(kls, list):
                for kl in kls:
                    if isinstance(kl, dict):
                        k_txt = str(kl.get("text") or "").strip()
                        if not k_txt:
                            continue
                        raw_hl = kl.get("highlight")
                        if isinstance(raw_hl, bool):
                            sep = "：" if "：" in k_txt else (":" if ":" in k_txt else "")
                            hl_str = k_txt.split(sep, 1)[1].strip() if (raw_hl and sep) else ""
                        elif raw_hl is None:
                            hl_str = ""
                        else:
                            hl_str = str(raw_hl).strip()
                        hc = str(kl.get("highlight_color") or "yellow").lower().strip()
                        norm_kls.append(
                            {
                                "text": k_txt,
                                "highlight": hl_str,
                                "highlight_color": "red" if ("red" in hc or "crimson" in hc) else ("green" if "green" in hc else "yellow"),
                            }
                        )
            if not norm_kls:
                cmp_src = sc.get("comparison") if isinstance(sc.get("comparison"), dict) else {}
                cmp_pts = [
                    str(x).strip()
                    for x in (list(cmp_src.get("left_points") or [])[:1] + list(cmp_src.get("right_points") or [])[:2])
                    if str(x).strip()
                ]
                if cmp_pts:
                    norm_kls = [
                        {
                            "text": pt[:26],
                            "highlight": (re.findall(r"\d[\d,\.]*%?萬?戶?元?倍?", pt) or [""])[0],
                            "highlight_color": "red" if i_p == len(cmp_pts) - 1 else "yellow",
                        }
                        for i_p, pt in enumerate(cmp_pts[:3])
                    ]
                else:
                    num_clauses = [
                        p.strip()
                        for p in re.split(r"[，。！？!?；;]", nar)
                        if p.strip() and re.search(r"\d", p)
                    ][:3]
                    src_clauses = num_clauses or [p.strip() for p in re.split(r"[，。！？!?]", nar) if p.strip()][:2]
                    norm_kls = [
                        {
                            "text": pt[:24],
                            "highlight": (re.findall(r"\d[\d,\.]*%?萬?戶?元?倍?", pt) or [""])[0],
                            "highlight_color": "red" if i_p == len(src_clauses) - 1 else "yellow",
                        }
                        for i_p, pt in enumerate(src_clauses)
                    ]
            sc["kinetic_lines"] = norm_kls

        # Normalize `comparison` (using pillar-appropriate column titles instead of food-only defaults!)
        if raw_mode == "product_comparison":
            cmp_raw = sc.get("comparison") if isinstance(sc.get("comparison"), dict) else {}
            parts = [p.strip() for p in re.split(r"[，。！？!?]", nar) if len(p.strip()) >= 5]
            l_pts = [str(x) for x in (cmp_raw.get("left_points") or parts[:2]) if str(x).strip()] or [nar[:22]]
            r_pts = [str(x) for x in (cmp_raw.get("right_points") or parts[2:4] or parts[-2:]) if str(x).strip()] or [nar[-22:]]
            is_food = dossier.category == "food_labeling"
            def_left = "包裝宣稱／表面標準" if is_food else "官方口徑／帳面宣稱"
            def_right = "成分實況／法規門檻" if is_food else "法規細項／實際換算"
            sc["comparison"] = {
                "heading": str(cmp_raw.get("heading") or sc["document_heading"] or dossier.topic[:24])[:28],
                "left_title": str(cmp_raw.get("left_title") or def_left)[:16],
                "left_points": l_pts[:3],
                "right_title": str(cmp_raw.get("right_title") or def_right)[:16],
                "right_points": r_pts[:3],
                "delta_badge": str(cmp_raw.get("delta_badge") or "關鍵落差")[:14],
            }
        else:
            sc["comparison"] = None

        # Normalize `comments` (up to 6 episode-specific comments)
        if raw_mode == "netizen_comments":
            cmts_raw = sc.get("comments") if isinstance(sc.get("comments"), list) else []
            norm_cmts = []
            for i_c, c_it in enumerate(cmts_raw[:6]):
                if isinstance(c_it, dict) and str(c_it.get("text") or "").strip():
                    norm_cmts.append(
                        {
                            "user": str(c_it.get("user") or f"@tw_citizen_{i_c+1}"),
                            "time": str(c_it.get("time") or f"{i_c+2} 小時前"),
                            "text": str(c_it["text"]).strip(),
                            "likes": int(c_it.get("likes") or (380 - i_c * 52)),
                        }
                    )
            if len(norm_cmts) < 4:
                parts = [p.strip() for p in re.split(r"[。！？!?；;]", nar) if len(p.strip()) >= 10]
                while len(norm_cmts) < 5 and parts:
                    k_i = len(norm_cmts)
                    txt_fb = parts[k_i % len(parts)]
                    if all(txt_fb != x["text"] for x in norm_cmts):
                        norm_cmts.append(
                            {
                                "user": f"@netizen_tw_{k_i+1}",
                                "time": f"{k_i+1} 小時前",
                                "text": txt_fb,
                                "likes": 420 - k_i * 63,
                            }
                        )
                    else:
                        break
            sc["comments"] = norm_cmts
        else:
            sc["comments"] = []

        if raw_mode == "ai_scene" and not sc["image_prompt"]:
            sc["image_prompt"] = (
                "Documentary close-up photography inside a bright modern retail store, "
                "clean unbranded packaging, shallow depth of field, natural lighting, no text, no letters"
            )

        cleaned.append(sc)
    return cleaned


_SATIRE_MARKER_CANDIDATES: tuple[str, ...] = (
    "假", "盤子", "智商稅", "狠活", "文字遊戲", "擦邊球", "灌水", "清庫存",
    "縮水", "台灣病", "統計魔術", "護航", "割韭菜", "話術", "糊弄",
)

_PILLAR_LEGAL_SCOPE_CLAUSES: dict[str, str] = {
    "food_labeling": (
        "本片引用的官方歷史公告、公開新聞、商品頁面與受訪發言，均依擷取當時（見畫面左上角 accessed 日期）之公開紀錄整理。"
        "歷史抽驗紀錄或單一通路資訊不等同於現行每一批商品之原料規格證明；本片亦未對所有個別業者的現售商品逐批進行實驗室採樣、DNA 或成分檢驗。"
        "影片所討論的品名與成分標示是否違反《食品安全衛生管理法》第 22 條、第 28 條或相關標示規範，應由衛生福利部食品藥物管理署及地方衛生主管機關依實際投入原料、完整標示與具體銷售情境調查認定。"
    ),
    "consumer_pricing": (
        "本片涉及之商品售價、份量規格、客製化收費規則、企業公開財報及媒體實測結果，均依影片製作時可取得之公開資料整理；"
        "不同門市、時段或促銷方案可能存在實際差異。相關定價拆分、容量變更或行銷標示是否涉及《消費者保護法》或《公平交易法》第 21 條等規範，"
        "應由消保官及公平交易委員會依具體個案事實認定。"
    ),
    "wage_labor_stats": (
        "本片引用之「總薪資」「經常性薪資」「中位數」「實質薪資」及「低薪人數／比例」，分別對應行政院主計總處、勞動部及國際組織（如 OECD）之不同統計期間與調查口徑。"
        "不同數據結果旨在呈現統計定義、母體範圍與加權方式之制度差異，並非宣稱同一統計標準下同時存在相互矛盾之官方數據。"
    ),
    "industry_policy": (
        "本片引用之關稅稅率、進口到岸價、產地收購價、政策預算及審計檢討報告，均取自農業部、經濟部、財政部、審計部及公開產業年報。"
        "本片旨在從公共利益角度檢視產業保護政策、資源配置效率與末端消費價格結構，不針對任何個別基層農漁酪農戶。"
    ),
    "macro_housing_policy": (
        "本片討論之社會住宅興辦進度（含新建、規劃中與包租代管）、租金補貼、房價所得比、匯率購買力及吉尼係數（Gini），"
        "分別引用內政部、中央銀行、主計總處、財政部及《經濟學人》、OECD、IMF 等公開資料；不同機構之抽樣母體、稅務資料範圍與推估模型各有差異，應依原始發布口徑理解。"
    ),
}


def build_episode_legal_shield(
    blueprint: EpisodeBlueprint,
    dossier: ResearchDossier,
) -> str:
    """Build an authentic @unicorn-roar per-episode lawyer-grade legal & methodology boundary statement."""
    full_corpus = " ".join(
        [blueprint.long_video.title, blueprint.short_video.title]
        + [s.narration for s in blueprint.long_video.scenes]
    )
    detected_terms = [t for t in _SATIRE_MARKER_CANDIDATES if t in full_corpus][:5]
    terms_str = "、".join(f"「{t}」" for t in detected_terms) if detected_terms else "反問與對比修辭"

    pillar_clause = _PILLAR_LEGAL_SCOPE_CLAUSES.get(
        blueprint.pillar,
        _PILLAR_LEGAL_SCOPE_CLAUSES["food_labeling"],
    )

    has_math = any(s.scene_mode == "kinetic_black" for s in blueprint.long_video.scenes)
    has_comments = any(s.scene_mode == "netizen_comments" for s in blueprint.long_video.scenes)

    sections = [
        "【內容性質、用語定義、資料口徑與評論範圍說明】",
        (
            f"一、公共議題討論定位\n"
            f"本影片針對「{blueprint.topic}」相關之公開法規、官方統計、市場結構與消費者知情權等可受公評之公共議題，"
            f"進行公開資料整理、跨國制度比較與獨立評論。"
        ),
        (
            f"二、評論修辭與主觀意圖邊界\n"
            f"本片標題、縮圖及口播中使用之 {terms_str} 等強烈評論或反諷性語彙，係針對資訊不對稱、標示落差或制度現象所作之評論性表達；"
            f"除片中已明確引述檢調起訴或主管機關裁罰公告之個案外，本片並非宣稱相關商品、企業或政策均已經司法或主管機關認定違法，"
            f"亦非認定任何特定業者或個人具有故意詐欺、造假之主觀犯意。"
        ),
        f"三、資料查證範圍與主管機關權限\n{pillar_clause}",
    ]

    if has_math or has_comments:
        extra_parts = []
        if has_math:
            extra_parts.append(
                "影片中呈現之價格結構換算、原料比例或預算／統計推算，旨在輔助理解公開數據與制度誘因；"
                "實際商業定價受物流冷鏈、包材、通路抽成、稅費與管銷成本等多重因素影響，相關價差不代表全數為特定業者之淨利。"
            )
        if has_comments:
            extra_parts.append(
                "引用媒體報導與網路公開留言，旨在呈現事件脈絡與社會輿論反應；個別網友留言僅代表該留言者個人觀點，不代表本頻道將其視為已經證實之客觀事實。"
            )
        sections.append("四、數據推算與輿論引用說明\n" + "\n".join(extra_parts))

    sections.append(
        "五、對事不對人與善意補充管道\n"
        "本片堅持對事不對人、不評論個人私領域，亦不作任何政黨選邊。本頻道以促進消費資訊透明與公共利益教育為目的；"
        "歡迎相關業者、公會或主管機關針對影片引用之公開資訊提出可供核對之具體補充資料，如日後有官方新制或來源更新，本頻道將視情況於說明欄補充說明。"
    )
    return "\n\n".join(sections)


def format_youtube_descriptions(
    blueprint: EpisodeBlueprint,
    dossier: ResearchDossier,
) -> tuple[str, str]:
    profile = load_channel_profile()
    legal_shield = build_episode_legal_shield(blueprint, dossier)

    cite_lines = ["【主要公開資料與法規參考來源】："]
    for c in dossier.citations:
        cite_lines.append(
            f"• [{c.source_id}] {c.publisher}（{c.published_date}）：{c.title} accessed:{c.accessed_date}\n  {c.url}"
        )
    tags_line = " ".join(f"#{t.lstrip('#')}" for t in blueprint.long_video.seo_tags[:8])

    long_desc = (
        f"{blueprint.long_video.title}\n\n"
        + legal_shield
        + "\n\n"
        + "\n".join(cite_lines)
        + f"\n\n{tags_line}\n\n"
        + profile["disclaimers"]["en"].strip()
        + "\n\n"
        + profile["disclaimers"]["zh_tw"].strip()
    )
    short_desc = (
        f"▶ 完整數據與法規拆解正片：《{blueprint.long_video.title}》\n\n"
        + "【評論範圍與來源說明】：本短片基於公開法規、官方統計與媒體報導進行公共利益評論；"
        "片中反諷修辭旨在凸顯制度與標示落差，並非對特定業者作違法或詐欺認定，個別個案仍以主管機關查核與正片說明欄完整來源為準。\n\n"
        + "\n".join(cite_lines[:6])
        + "\n\n"
        + profile["disclaimers"]["zh_tw"].strip()
    )
    return long_desc, short_desc


def generate_episode_blueprint(
    candidate: TopicCandidate,
    dossier: ResearchDossier,
    run_dir: Path,
    scale_factor: float = 0.82,
) -> EpisodeBlueprint:
    """Generate 32B 6-Act Long script + Showrunner Critic Title + Traffic-Push Short."""
    playbook = load_distilled_playbook()
    passes = _build_six_act_passes(candidate, dossier, playbook, scale_factor=scale_factor)

    cached_passes = run_dir / "temp" / "llm_passes_out.json"
    pass_results: list[dict[str, str]] | None = None
    if cached_passes.exists():
        try:
            pass_results = json.loads(cached_passes.read_text(encoding="utf-8")).get("passes")
        except Exception:
            pass_results = None

    if not pass_results:
        try:
            pass_results = _execute_passes_gemini4_hydrogen(passes, run_dir)
        except Exception as exc_h4:
            print(f"[WARN] Gemini 4 Hydrogen unavailable ({exc_h4}); falling back to secondary LLM.", flush=True)
            if os.environ.get("OPENAI_API_KEY"):
                pass_results = _execute_passes_local_or_api(passes, run_dir)
            else:
                try:
                    pass_results = _execute_passes_rtx6000(passes, run_dir)
                except Exception:
                    pass_results = _execute_passes_local_or_api(passes, run_dir)

    all_long_raw_scenes: list[dict[str, Any]] = []
    short_parsed: dict[str, Any] = {}
    critic_parsed: dict[str, Any] = {}

    for pr in pass_results:
        pid = pr["id"]
        try:
            obj = _ensure_zhtw(_extract_json_dict(pr["content"]))
        except Exception:
            continue
        if pid == "short_promo_pass":
            short_parsed = obj
        elif pid == "showrunner_critic_pass":
            critic_parsed = obj
        else:
            all_long_raw_scenes.extend(obj.get("scenes", []))

    profile = load_channel_profile()
    ch_name = profile["channel"]["name"]
    ch_handle = profile["channel"]["handle"]

    clean_long_scenes = _sanitize_scene_list(all_long_raw_scenes, "L", dossier, is_short=False)
    clean_short_scenes = _sanitize_scene_list(
        short_parsed.get("scenes", []), "S", dossier, is_short=True
    )
    if ch_name != "獨角獸那麼叫":
        for sc_item in clean_long_scenes + clean_short_scenes:
            sc_item["narration"] = _rebrand_text_if_needed(sc_item["narration"], ch_name, ch_handle)
            for cm in sc_item.get("comments") or []:
                if isinstance(cm, dict) and cm.get("text"):
                    cm["text"] = _rebrand_text_if_needed(str(cm["text"]), ch_name, ch_handle)

    long_title = _rebrand_text_if_needed(
        re.sub(r"\s*/\s*", "", str(critic_parsed.get("long_title") or candidate.proposed_title)).strip(),
        ch_name,
        ch_handle,
    )
    seo_tags = [
        _rebrand_text_if_needed(str(t), ch_name, ch_handle)
        for t in (
            critic_parsed.get("seo_tags")
            or [ch_name, "台灣", "公開資訊", "法規拆解", "消費者權益"]
        )
    ]
    if ch_name not in seo_tags:
        seo_tags.insert(0, ch_name)

    hook_l1 = _rebrand_text_if_needed(
        str(
            critic_parsed.get("top_hook_line1")
            or short_parsed.get("top_hook_line1")
            or candidate.short_hook_question[:9]
        ).strip(),
        ch_name,
        ch_handle,
    )
    hook_l2 = _rebrand_text_if_needed(
        str(
            critic_parsed.get("top_hook_line2")
            or short_parsed.get("top_hook_line2")
            or "真相是什麼 回答我!"
        ).strip(),
        ch_name,
        ch_handle,
    )
    l2_color_raw = str(critic_parsed.get("hook_line2_color") or short_parsed.get("hook_line2_color") or "red").lower()
    l2_color: Literal["red", "yellow", "white"] = (
        "red" if "red" in l2_color_raw else ("white" if "white" in l2_color_raw else "yellow")
    )
    s_title = _rebrand_text_if_needed(
        str(
            critic_parsed.get("short_title")
            or short_parsed.get("title")
            or f"{hook_l1}，{hook_l2} #{ch_name} #回答我"
        ).strip(),
        ch_name,
        ch_handle,
    )
    if s_title.startswith("#"):
        s_title = f"{hook_l1}，{hook_l2} {s_title}"

    long_cjk = len(re.findall(r"[\u4e00-\u9fff]", "".join(s["narration"] for s in clean_long_scenes)))
    short_cjk = len(re.findall(r"[\u4e00-\u9fff]", "".join(s["narration"] for s in clean_short_scenes)))

    bp = EpisodeBlueprint(
        topic=candidate.proposed_title,
        pillar=candidate.pillar,
        long_cjk_chars=long_cjk,
        short_cjk_chars=short_cjk,
        long_video=LongVideoSpec.model_validate(
            {
                "title": long_title,
                "seo_tags": seo_tags,
                "thumbnail_line1": _rebrand_text_if_needed(
                    str(critic_parsed.get("thumbnail_line1") or "").strip(),
                    ch_name,
                    ch_handle,
                ),
                "thumbnail_line2": _rebrand_text_if_needed(
                    str(critic_parsed.get("thumbnail_line2") or "").strip(),
                    ch_name,
                    ch_handle,
                ),
                "thumbnail_image_prompt": str(critic_parsed.get("thumbnail_image_prompt") or "").strip(),
                "thumbnail_style": str(critic_parsed.get("thumbnail_style") or "").strip(),
                "thumbnail_color_polarity": str(critic_parsed.get("thumbnail_color_polarity") or "").strip(),
                "scenes": clean_long_scenes,
            }
        ),
        short_video=ShortVideoSpec.model_validate(
            {
                "title": s_title,
                "top_hook_line1": hook_l1,
                "top_hook_line2": hook_l2,
                "hook_line2_color": l2_color,
                "hook_highlight_words": [
                    str(w) for w in (short_parsed.get("hook_highlight_words") or ["回答我!"])
                ],
                "scenes": clean_short_scenes,
            }
        ),
    )
    bp.long_description, bp.short_description = format_youtube_descriptions(bp, dossier)
    return bp
