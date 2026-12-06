"""Taiwanese Mandarin TTS Pronunciation & Text Normalization Engine (`tw_pronunciation.py`).

Provides engine-decoupled normalization paths while keeping on-screen subtitles in 100% pure `zh-TW`:
1. `normalize_text_for_cosy`: Native `Fun-CosyVoice3` Qwen-BPE & phoneme-token (`[j][iǎo]`, `[l][è][s][è]`,
   `[p][ù]`) normalizer — ZERO fake-character homophone hacks, ZERO spaced-letter BPE fragmentation (`" G D P "`),
   and preserves natural clause punctuation (`，`, `？`, `！`).
2. `normalize_text_for_taiwan_tts`: Legacy `F5-TTS` (`rjieba` + `pypinyin`) fallback normalizer.
"""
from __future__ import annotations

import re

import cn2an
from opencc import OpenCC

_CC_TW2S = OpenCC("tw2s")

# Words where `著` is read `zhù` / `zhuó` (NOT particle `zhe`!)
_ZHU_WORDS = (
    "顯著", "著名", "著作", "著稱", "著手", "著重", "著陸", "著落",
    "執著", "附著", "衣著", "著想", "著迷", "著急", "著火", "著涼",
)

# Shared semantic & Taiwan Mandarin domain expansions (valid for BOTH CosyVoice3 & F5-TTS)
_SHARED_TW_LEXICON: list[tuple[str, str]] = [
    ("調合油", "調和油"),
    ("調合", "調和"),
    ("過分", "過份"),
    ("CP值", "C P值"),
    ("Look at my eyes", ""),
    ("look at my eyes", ""),
    ("Threads", "脆"),
    ("Omega-3", "歐米茄三"),
    ("Omega3", "歐米茄三"),
    ("omega-3", "歐米茄三"),
    ("CXS 33-1981標準", "三十三號標準"),
    ("CXS 33-1981規範", "三十三號規範"),
    ("CXS 33-1981", "三十三號規範"),
    ("CXS", "國際標準"),
    ("聯合國Codex", "聯合國食品法典"),
    ("國際Codex", "國際食品法典"),
    ("Codex標準", "國際法典標準"),
    ("Codex分級", "國際法典分級"),
    ("Codex規範", "國際法典規範"),
    ("Codex", "國際食品法典"),
    ("Yahoo奇摩", "雅虎奇摩"),
    ("Yahoo", "雅虎"),
    ("UDN", "聯合新聞網"),
    ("CNA", "中央社"),
    ("OECD", "經合組織"),
    ("IMF", "國際貨幣基金"),
    ("WTO", "世貿組織"),
    ("PPP", "購買力平價"),
    ("Gini係數", "吉尼係數"),
    ("Gini", "吉尼"),
    ("OURs都市改革組織", "都市改革組織"),
    ("OURs", "都市改革組織"),
    ("日本JAS", "日本農林標準"),
    ("JAS", "日本農林標準"),
    ("IOC", "國際橄欖油理事會"),
    ("FDA", "食藥署"),
    ("100%", "百分之百"),
]

# Legacy F5-TTS-only lexicon (`rjieba` + `pypinyin` character/spaced-letter workarounds)
_F5_ONLY_LEXICON: list[tuple[str, str]] = [
    ("硬拗", "硬凹"),
    ("拗不過", "凹不過"),
    ("強拗", "強凹"),
    ("垃圾", "樂色"),
    ("角色", "腳色"),
    ("曝光", "鋪光"),
    ("CP值", "西批值"),
    ("C P值", "西批值"),
    ("QR Code", "Q R 扣"),
    ("TVBS", "T V B S "),
    ("KPI", " K P I "),
    ("SOP", " S O P "),
    ("GDP", " G D P "),
    ("CPI", " C P I "),
    ("CNS", " C N S "),
    ("APP", " A P P "),
]

# CosyVoice3 native lexicon (clean BPE acronyms + Taiwan lexical replacements + verified `[initial][final]` tokens)
_COSY_PLAIN_LEXICON: list[tuple[str, str]] = [
    ("C P值", "CP值"),
    ("QR Code", "QR扣"),
    ("硬拗", "硬凹"),
    ("拗不過", "凹不過"),
    ("強拗", "強凹"),
    ("視頻", "影片"),
    ("軟件", "軟體"),
    ("信息", "資訊"),
]

# Every `[initial]` and `[final]` below is 100% verified in `CosyVoice3Tokenizer.special_tokens`:
# 1. Cross-strait heteronyms (`教育部國語讀音` vs Mainland Putonghua)
# 2. Anti-Beijing neutral-tone swallowing (`防北京話輕聲吞音` — enforces full Taiwanese second-syllable tone)
_COSY_PINYIN_HOTFIXES: list[tuple[str, str]] = [
    # Core Taiwan Mandarin signature pronunciations
    ("垃圾", "[l][è][s][è]"),
    ("角色", "[j][iǎo]色"),
    ("曝光", "[p][ù]光"),
    ("因為", "因[w][éi]"),
    ("企業", "[q][ì]業"),
    ("綜合", "[z][òng]合"),
    ("法國", "[f][à]國"),
    ("亞洲", "[y][ǎ]洲"),
    ("發酵", "發[x][iào]"),
    ("混淆", "混[y][áo]"),
    ("年撒", "年[s][ǎ]"),
    ("撒錢", "[s][ǎ]錢"),
    ("撒幣", "[s][ǎ]幣"),
    ("大撒", "大[s][ǎ]"),
    ("撒三百", "[s][ǎ]三百"),
    # `微` = wéi (2nd tone in Taiwan, NOT wēi)
    ("微調", "[w][éi]調"),
    ("微小", "[w][éi]小"),
    ("微弱", "[w][éi]弱"),
    ("微妙", "[w][éi]妙"),
    ("微幅", "[w][éi]幅"),
    ("微薄", "[w][éi]薄"),
    ("微量", "[w][éi]量"),
    # `危` = wéi (2nd tone in Taiwan, NOT wēi)
    ("危機", "[w][éi]機"),
    ("危險", "[w][éi]險"),
    ("危害", "[w][éi]害"),
    ("危及", "[w][éi]及"),
    # `期` = qí (2nd tone in Taiwan, NOT qī)
    ("星期", "星[q][í]"),
    ("長期", "長[q][í]"),
    ("短期", "短[q][í]"),
    ("近期", "近[q][í]"),
    ("期間", "[q][í]間"),
    ("期待", "[q][í]待"),
    ("期限", "[q][í]限"),
    ("到期", "到[q][í]"),
    ("預期", "預[q][í]"),
    ("同期", "同[q][í]"),
    ("空窗期", "空窗[q][í]"),
    ("分期", "分[q][í]"),
    ("定期", "定[q][í]"),
    ("初期", "初[q][í]"),
    ("後期", "後[q][í]"),
    ("過期", "過[q][í]"),
    ("時期", "時[q][í]"),
    ("日期", "日[q][í]"),
    # `究` = jiù (4th tone in Taiwan, NOT jiū)
    ("研究", "研[j][iù]"),
    ("追究", "追[j][iù]"),
    ("終究", "終[j][iù]"),
    ("講究", "講[j][iù]"),
    ("究竟", "[j][iù]竟"),
    # `績` = jī (1st tone in Taiwan, NOT jì)
    ("成績", "成[j][ī]"),
    ("績效", "[j][ī]效"),
    ("業績", "業[j][ī]"),
    ("政績", "政[j][ī]"),
    ("戰績", "戰[j][ī]"),
    ("功績", "功[j][ī]"),
    # `擊` = jí (2nd tone in Taiwan, NOT jī)
    ("攻擊", "攻[j][í]"),
    ("打擊", "打[j][í]"),
    ("衝擊", "衝[j][í]"),
    ("目擊", "目[j][í]"),
    ("突擊", "突[j][í]"),
    ("點擊", "點[j][í]"),
    # `暫` = zhàn, `潛` = qiǎn, `液` = yì, `攜` = xī, `載` = zǎi, `偽` = wèi
    ("暫時", "[zh][àn]時"),
    ("暫停", "[zh][àn]停"),
    ("暫緩", "[zh][àn]緩"),
    ("短暫", "短[zh][àn]"),
    ("潛在", "[q][iǎn]在"),
    ("潛力", "[q][iǎn]力"),
    ("潛規則", "[q][iǎn]規則"),
    ("液體", "[y][ì]體"),
    ("汁液", "汁[y][ì]"),
    ("血液", "血[y][ì]"),
    ("溶液", "溶[y][ì]"),
    ("攜帶", "[x][ī]帶"),
    ("攜手", "[x][ī]手"),
    ("下載", "下[z][ǎi]"),
    ("刊載", "刊[z][ǎi]"),
    ("記載", "記[z][ǎi]"),
    ("虛偽", "虛[w][èi]"),
    ("偽造", "[w][èi]造"),
    # Anti-Beijing neutral-tone swallowing (`防輕聲吞音`: full Taiwanese second-syllable tones)
    ("我們", "我[m][én]"),
    ("漂亮", "漂[l][iàng]"),
    ("知道", "知[d][ào]"),
    ("東西", "東[x][ī]"),
    ("事情", "事[q][íng]"),
    ("地方", "地[f][āng]"),
    ("關係", "關[x][ì]"),
    ("消息", "消[x][í]"),
    ("休息", "休[x][í]"),
    ("便宜", "[p][ián][y][í]"),
    ("清楚", "清[ch][ǔ]"),
    ("告訴", "告[s][ù]"),
    ("明白", "明[b][ái]"),
    ("喜歡", "喜[h][uān]"),
    ("認識", "認[sh][ì]"),
    ("麻煩", "麻[f][án]"),
    ("客氣", "客[q][ì]"),
    ("過去", "過[q][ù]"),
    ("仔細", "仔[x][ì]"),
    ("先生", "先[sh][ēng]"),
]


def _year_to_digits_cn(m: re.Match[str]) -> str:
    digits_map = str.maketrans("0123456789", "零一二三四五六七八九")
    return m.group(1).translate(digits_map) + "年"


def _fraction_to_cn(m: re.Match[str]) -> str:
    num = cn2an.an2cn(m.group(1))
    den = cn2an.an2cn(m.group(2))
    return f"{den}分之{num}"


def _percent_range_to_cn(m: re.Match[str]) -> str:
    a = cn2an.an2cn(m.group(1))
    b = cn2an.an2cn(m.group(2))
    return f"百分之{a}到{b}"


def _percent_to_cn(m: re.Match[str]) -> str:
    raw = m.group(1)
    if raw == "100":
        return "百分之百"
    return "百分之" + cn2an.an2cn(raw)


def _normalize_shared_mandarin_core(text: str, extra_lexicon: list[tuple[str, str]]) -> str:
    out = text.strip()
    # 1. Strip parenthetical Latin glosses like `(Extra Virgin Olive Oil)` that cause code-switching
    out = re.sub(r"[（(][A-Za-z0-9\s,\-\./&]+[)）]", "", out)

    # 2. Apply shared + engine-specific lexicon
    for src, dst in _SHARED_TW_LEXICON:
        out = out.replace(src, dst)
    for src, dst in extra_lexicon:
        out = out.replace(src, dst)

    # 3. Protect `著` words pronounced `zhù`/`zhuó` with placeholders, then turn particle `著` -> `着` (`zhe`)
    placeholders: dict[str, str] = {}
    for idx, zw in enumerate(_ZHU_WORDS):
        if zw in out:
            ph = f"__ZHU{idx}__"
            placeholders[ph] = zw
            out = out.replace(zw, ph)
    out = out.replace("著", "着")
    for ph, zw in placeholders.items():
        out = out.replace(ph, zw)

    # 4. Normalize symbols, currencies, ranges, fractions, years, and percentages BEFORE general numbers
    out = out.replace("〇", "零")
    out = out.replace("NT$", "新台幣").replace("US$", "美金").replace("$", "元")
    out = out.replace("±", "正負").replace("≠", "不等於").replace("≥", "大於等於").replace("≤", "小於等於")

    # Chinese-numeral percentages (e.g. `九點三六％`, `一％到三％`, `一到三％`)
    _cn_num = r"[零一二三四五六七八九十百千萬兩點]+"
    out = re.sub(rf"({_cn_num})\s*[%％]\s*[~～\-－至到]\s*({_cn_num})\s*[%％]", r"百分之\1到百分之\2", out)
    out = re.sub(rf"({_cn_num})\s*[~～\-－至到]\s*({_cn_num})\s*[%％]", r"百分之\1到\2", out)
    out = re.sub(rf"({_cn_num})\s*[%％]", r"百分之\1", out)

    out = re.sub(r"(\d+(?:\.\d+)?)\s*[~～\-－至到]\s*(\d+(?:\.\d+)?)\s*[%％]", _percent_range_to_cn, out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[%％]", _percent_to_cn, out)
    out = re.sub(r"(?<!\d)([1-9])\s*/\s*([2-9]|10|100)(?!\d)", _fraction_to_cn, out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[~～\-－]\s*(\d+(?:\.\d+)?)", r"\1到\2", out)
    out = re.sub(r"(?<!\d)(19\d{2}|20\d{2})年", _year_to_digits_cn, out)
    out = re.sub(
        r"(?<!\d)(19\d{2}|20[0-3]\d)(?!\d|[年萬千百億元人件戶度倍%％.])",
        lambda m: m.group(1).translate(str.maketrans("0123456789", "零一二三四五六七八九")),
        out,
    )
    out = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", out)

    # 5. Convert remaining Arabic numbers so durations (`17年 -> 十七年`) and Minguo years (`102年 -> 一百零二年`) read naturally
    out = re.sub(r"\d+(?:\.\d+)?", lambda m: cn2an.an2cn(m.group(0)), out)

    # 6. Natural Taiwan Mandarin `二` -> `兩` before classifiers/units
    out = re.sub(
        r"(?<![一二三四五六七八九十百千萬億第零點])二([萬千百個件罐瓶種倍成次家款桶層幕條項年天週歲])",
        r"兩\1",
        out,
    )
    out = out.replace("兩年級", "二年級")

    # 7. Clean inline brackets/quotes & collapse duplicate punctuation
    out = re.sub(r"[「」『』《》【】]", "", out)
    out = re.sub(r"[—…]+", "，", out)
    out = re.sub(r"[，,、；;：:]{2,}", "，", out)
    return out


def normalize_text_for_cosy(
    text: str,
    use_pinyin_hotfix: bool = True,
    preserve_clause_comma: bool = False,
    keep_traditional: bool = False,
) -> str:
    """Normalize Taiwan Traditional Chinese script specifically for `Fun-CosyVoice3` Qwen-BPE + HiFT.

    - Keeps acronyms intact (`GDP`, `KPI`, `CPI`, `TVBS`) without F5's spaced-letter fragmentation.
    - Uses CosyVoice3's native `[pinyin]` special tokens for Taiwan Mandarin heteronyms (`垃圾 -> [l][è][s][è]`,
      `角色 -> [j][iǎo]色`, `曝光 -> [p][ù]光`) instead of semantically corrupt homophone characters (`乐色/铺光`).
    - When `keep_traditional=True` (native zh-TW Taiwanese LoRA + instruct2), preserves 100% Traditional Chinese
      tokens instead of forcing OpenCC `tw2s` Simplified Chinese.
    - Preserves `?`/`！` intonation marks (never flattens `?`/`!` into `。`).
    """
    out = _normalize_shared_mandarin_core(text, _COSY_PLAIN_LEXICON)

    if keep_traditional:
        out = out.replace("点", "點").replace("亿", "億").replace("万", "萬")
        if use_pinyin_hotfix:
            for src_w, pin_dst in sorted(_COSY_PINYIN_HOTFIXES, key=lambda kv: len(kv[0]), reverse=True):
                if src_w in out:
                    out = out.replace(src_w, pin_dst)
    else:
        # Protect Taiwan heteronym targets with ASCII placeholders before OpenCC `tw2s`,
        # converting any remaining CJK characters inside `pin_dst` via `_CC_TW2S` as well.
        hotfix_phs: dict[str, str] = {}
        if use_pinyin_hotfix:
            for idx, (src_w, pin_dst) in enumerate(sorted(_COSY_PINYIN_HOTFIXES, key=lambda kv: len(kv[0]), reverse=True)):
                if src_w in out:
                    ph = f"__CPIN{idx}__"
                    hotfix_phs[ph] = _CC_TW2S.convert(pin_dst)
                    out = out.replace(src_w, ph)

        out = _CC_TW2S.convert(out)
        # Fix OpenCC `隻` / `幺` variant conversions (`還是隻 -> 还是只`, `為什幺 -> 为什么`)
        out = (
            out.replace("还是隻", "还是只")
            .replace("隻是", "只是")
            .replace("隻有", "只有")
            .replace("隻能", "只能")
            .replace("什幺", "什么")
            .replace("怎幺", "怎么")
            .replace("那幺", "那么")
            .replace("这幺", "这么")
        )

        for ph, pin_dst in hotfix_phs.items():
            out = out.replace(ph, pin_dst)

    out = re.sub(r"\s+", " ", out).strip()
    out = out.replace("?", "？").replace("!", "！")
    if preserve_clause_comma:
        if out and out[-1] not in "。！？，；":
            out += "。"
        return out

    out = out.rstrip("，,、；;：:")
    if out and out[-1] not in "。！？":
        out += "。"
    return out


def normalize_text_for_breezy(
    text: str,
    preserve_clause_comma: bool = False,
) -> str:
    """Normalize Taiwan Traditional Chinese script for `MediaTek-Research/BreezyVoice-300M` + `g2pW`."""
    breezy_lexicon = list(_COSY_PLAIN_LEXICON) + [
        ("TIWA", "台灣國際勞工協會"),
        ("Zack", "札克"),
    ]
    out = _normalize_shared_mandarin_core(text, breezy_lexicon)
    out = (
        out.replace("点", "點")
        .replace("亿", "億")
        .replace("万", "萬")
        .replace("着", "著")
        .replace("〇", "零")
    )
    out = re.sub(r"\s+", " ", out).strip()
    out = out.replace("?", "？").replace("!", "！")
    if preserve_clause_comma:
        if out and out[-1] not in "。！？，；":
            out += "。"
        return out
    out = out.rstrip("，,、；;：:")
    if out and out[-1] not in "。！？":
        out += "。"
    return out


def normalize_text_for_taiwan_tts(text: str) -> str:
    """Convert Taiwan Traditional Chinese script into spoken Mandarin for legacy `F5-TTS` (`rjieba` + `pypinyin`)."""
    out = _normalize_shared_mandarin_core(text, _F5_ONLY_LEXICON)
    out = _CC_TW2S.convert(out)
    out = re.sub(r"\s+", " ", out).strip()
    out = out.rstrip("，,、；;：:")
    if out and out[-1] not in "。！？!?":
        out += "。"
    return out
