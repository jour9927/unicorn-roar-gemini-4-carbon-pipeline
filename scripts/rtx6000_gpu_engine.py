#!/usr/bin/env python3
"""V2 Unified PyTorch Heavy-Compute Engine for Colab RTX PRO 6000 (96GB) & CUDA Nodes.

V2 Station Upgrades:
1. `llm_generate`    — Upgraded to `unsloth/Qwen2.5-32B-Instruct-bnb-4bit` (32B NF4 on CUDA)
                       with multi-pass 6-Act + Showrunner Critic support & continuation length gate.
2. `synthesize_voice`— PyTorch F5-TTS owner voice cloning + Editor Breath-Cut Trimmer (`自動剪氣口`:
                       removes internal dead air > 95ms down to 35ms with 6ms cosine crossfades) +
                       `-13.2 LUFS` broadcast loudness normalization + 11-14 char crisp subtitle cues.
3. `generate_images` — Upgraded from 4-step Lightning to 24-step `stabilityai/stable-diffusion-xl-base-1.0`
                       (`EulerDiscreteScheduler`, `CFG=6.5`) for artifact-free photorealistic visuals.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore", category=UserWarning)


def _to_zhtw(text: str) -> str:
    try:
        from opencc import OpenCC
        out = OpenCC("s2tw").convert(text)
    except Exception:
        out = text
    for src_w, dst_w in (
        ("三讀透過", "三讀通過"),
        ("全數透過", "全數通過"),
        ("有條件透過", "有條件通過"),
        ("一毛未刪透過", "一毛未刪通過"),
        ("立院透過撥補", "立院通過撥補"),
        ("立法院透過的711", "立法院通過的711"),
        ("立法院透過追加預算", "立法院通過追加預算"),
        ("選舉前透過臺電", "選舉前通過臺電"),
        ("也透過主決議", "也通過主決議"),
        ("表態支援民生", "表態支持民生"),
        ("表決透過", "表決通過"),
        ("審查透過", "審查通過"),
        ("隻是", "只是"),
        ("隻讓", "只讓"),
        ("隻有", "只有"),
        ("隻能", "只能"),
        ("隻剩", "只剩"),
    ):
        out = out.replace(src_w, dst_w)
    return out


_SUB_PROTECTED_COMPOUNDS = (
    "特級初榨橄欖油", "特級初榨", "橄欖粕油", "純橄欖油", "橄欖油", "芥花油", "調合油", "果渣油", "基礎油",
    "銅葉綠素", "食藥署", "消保處", "食安處", "自由健康網", "自由時報", "聯合新聞網", "環境資訊中心",
    "公視新聞", "Yahoo奇摩新聞", "Yahoo新聞", "卡優新聞", "上下游", "愛之味", "寶素齋", "蒙特樂", "大統假油",
    "二度預告", "標示新制", "分類標示", "標示草案", "強制標示", "不法獲利", "較經濟實惠", "經濟實惠",
    "大宗物資", "逆向推定", "資訊不對稱", "劣幣驅逐良幣", "專案稽查", "衛生標準", "國家標準",
    "國際規範", "國際標準", "業者雜音", "一路拖到", "拖到", "抓到", "分不清", "看不出",
    "加拿大", "義大利", "消費者", "計算機", "擋箭牌", "空窗期", "留言區",
)
_SUB_ATOMIC_RE = re.compile(
    r"look\s+at\s+my\s+eyes"
    r"|CXS\s*33-1981"
    r"|QR\s*Code"
    r"|Omega-?3"
    r"|(?:民國|第\s*)?\d[\d,]*(?:萬\d[\d,]*)?(?:[.~～\-/]\d+)*(?:\s*[%％]|年\d+月\d+日|年\d+月|月\d+日|年代|年|月|日|號|公升|毫升|公斤|公克|萬元|億元|千萬|百萬|萬戶|萬|元|件|類|倍|份|成|歲|度|條|項|款|個|種|罐|瓶|家|處|戶)?"
    r"|[A-Za-z][A-Za-z0-9\-._]*"
    r"|" + "|".join(re.escape(w) for w in sorted(_SUB_PROTECTED_COMPOUNDS, key=len, reverse=True)),
    re.IGNORECASE,
)
_SUB_QTY_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:公升|毫升|公斤|公克|件|類|倍|份|成|個|種|罐|瓶|家|款)$")
_SUB_BREAK_BEFORE = {
    "但是", "結果", "因為", "所以", "其實", "還是", "卻是", "而是", "而且", "如果",
    "導致", "加上", "等於", "反觀", "偏偏", "難怪", "甚至", "尤其", "只要", "一旦",
    "卻", "而", "但", "還", "仍", "更", "就", "才", "都", "也", "只", "又", "竟",
    "把", "被", "讓", "將", "對", "從", "到", "在", "跟", "與", "或", "和", "及", "向", "依", "靠", "用",
    "加", "混", "配", "一路拖到",
}
_SUB_BREAK_AFTER = ("年", "月", "日", "後", "前", "時", "裡", "上", "下", "內", "外", "、")
_SUB_NO_END = {"的", "之", "與", "跟", "和", "或", "及", "在", "從", "到", "把", "被", "讓", "對", "連", "較", "更", "最", "很", "太", "不", "沒"}
_SUB_NO_START = {"的", "了", "著", "過", "嗎", "呢", "吧", "啊", "喔", "嘛", "時", "後", "裡", "內", "上", "下"}


def _visual_cjk_width(s: str) -> float:
    w = 0.0
    for ch in s:
        if ch.isspace():
            w += 0.25
        elif ord(ch) < 128:
            w += 0.52
        else:
            w += 1.0
    return w


def _tokenize_sub_clause(clause: str) -> list[str]:
    from opencc import OpenCC
    import rjieba

    cc_t2s = OpenCC("t2s")

    def _jb(sub: str) -> list[str]:
        out_t: list[str] = []
        for p in re.split(r"(、)", sub):
            if not p:
                continue
            if p == "、":
                if out_t:
                    out_t[-1] += "、"
                continue
            simp = "".join(cc_t2s.convert(ch)[0] for ch in p)
            idx = 0
            for w in rjieba.cut(simp):
                ln = len(w)
                out_t.append(p[idx : idx + ln])
                idx += ln
        return out_t

    toks: list[str] = []
    pos = 0
    for m in _SUB_ATOMIC_RE.finditer(clause):
        if m.start() > pos:
            toks.extend(_jb(clause[pos : m.start()]))
        toks.append(m.group(0))
        pos = m.end()
    if pos < len(clause):
        toks.extend(_jb(clause[pos:]))
    return [t for t in toks if t]


def _split_sub_recursive(clause: str, soft_max_vw: float, out: list[str]) -> None:
    vw = _visual_cjk_width(clause)
    if vw <= soft_max_vw:
        c = clause.rstrip("、").strip()
        if c:
            out.append(c)
        return
    tokens = _tokenize_sub_clause(clause)
    if len(tokens) <= 1:
        c = clause.rstrip("、").strip()
        if c:
            out.append(c)
        return

    best_k: int | None = None
    best_score = -1e9
    target_left = vw * 0.50 if vw <= soft_max_vw * 1.85 else min(soft_max_vw - 1.0, vw * 0.38)
    cum_vw = 0.0
    for k in range(1, len(tokens)):
        cum_vw += _visual_cjk_width(tokens[k - 1])
        rem_vw = vw - cum_vw
        if cum_vw < 4.5 or rem_vw < 4.5 or cum_vw > soft_max_vw + 0.8:
            continue
        lt, rt = tokens[k - 1], tokens[k]
        score = -abs(cum_vw - target_left) * 1.6
        if rt in _SUB_BREAK_BEFORE:
            score += 4.5
        if lt.endswith(_SUB_BREAK_AFTER):
            score += 4.0
        if _SUB_QTY_RE.match(lt.rstrip("、")):
            score -= 4.5
        if lt.rstrip("、") in _SUB_NO_END:
            score -= 9.0
        if rt.rstrip("、") in _SUB_NO_START:
            score -= 9.0
        if score > best_score:
            best_score = score
            best_k = k
    if best_k is None:
        cum = 0.0
        best_k = 1
        for k in range(1, len(tokens)):
            cum += _visual_cjk_width(tokens[k - 1])
            if cum <= soft_max_vw:
                best_k = k
    ls = "".join(tokens[:best_k]).rstrip("、").strip()
    rs = "".join(tokens[best_k:]).strip()
    if ls:
        out.append(ls)
    if rs:
        _split_sub_recursive(rs, soft_max_vw, out)


def split_subtitle_phrases(
    text: str,
    max_chars: int = 18,
    preserve_tone_punct: bool = True,
    join_short_pairs: bool = True,
) -> list[str]:
    """Split Traditional Chinese narration into @unicorn-roar authentic subtitle cues (8,721-cue VTT laws)."""
    text = _to_zhtw(text)
    cleaned = re.sub(r"[「」『』《》【】]", "", text).strip()
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "\u0007", cleaned)
    tokens = [t.replace("\u0007", ",") for t in re.split(r"([，,。！？!?；;：:\n]+)", cleaned)]
    soft_max_vw = float(max_chars) + 2.2

    raw_items: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        rc = tokens[i].strip(" —…")
        sep = tokens[i + 1] if (i + 1) < len(tokens) else ""
        i += 2
        if not rc:
            continue
        end_mark = ""
        if preserve_tone_punct:
            if "？" in sep or "?" in sep:
                end_mark = "?"
            elif "！" in sep or "!" in sep:
                end_mark = "!"
        sub_out: list[str] = []
        _split_sub_recursive(rc, soft_max_vw, sub_out)
        for idx_s, s_piece in enumerate(sub_out):
            mark = end_mark if idx_s == len(sub_out) - 1 else ""
            raw_items.append((s_piece + mark, sep))

    if not raw_items:
        return [cleaned[:max_chars]] if cleaned else []

    if not join_short_pairs or max_chars <= 15:
        return [x[0] for x in raw_items]

    merged: list[str] = []
    k = 0
    pair_cap_vw = float(max_chars) + 1.8
    while k < len(raw_items):
        cur_txt, cur_sep = raw_items[k]
        is_comma_like = not any(ch in cur_sep for ch in "。！？!?\n")
        if (
            is_comma_like
            and not cur_txt.endswith(("?", "!"))
            and (k + 1) < len(raw_items)
            and _visual_cjk_width(cur_txt) <= 10.5
        ):
            nxt_txt, _ = raw_items[k + 1]
            combined = f"{cur_txt} {nxt_txt}"
            if _visual_cjk_width(combined) <= pair_cap_vw and _visual_cjk_width(nxt_txt) <= 11.5:
                merged.append(combined)
                k += 2
                continue
        merged.append(cur_txt)
        k += 1
    return merged


def split_into_tts_clauses(text: str, target_max: int = 34) -> list[tuple[str, str]]:
    """Break scene narration into 16-36 char spoken clauses so F5-TTS preserves natural pitch & prosody!

    Returns list of `(clause_text_with_punct, ending_punct)`.
    """
    text = _to_zhtw(text).strip()
    tokens = re.split(r"([。！？!?；;，,：:])", text)
    raw_clauses: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        seg = tokens[i].strip()
        punct = tokens[i + 1] if (i + 1) < len(tokens) else "。"
        i += 2
        if not seg:
            continue
        raw_clauses.append((seg, punct))

    merged: list[tuple[str, str]] = []
    buf_txt = ""
    for seg, punct in raw_clauses:
        cand = f"{buf_txt}，{seg}" if buf_txt else seg
        is_strong_end = punct in "。！？!?；;"
        if is_strong_end or len(cand) >= 20:
            if len(cand) > target_max and buf_txt:
                merged.append((buf_txt + "，", "，"))
                merged.append((seg + punct, punct))
            else:
                merged.append((cand + punct, punct))
            buf_txt = ""
        else:
            buf_txt = cand
    if buf_txt:
        merged.append((buf_txt + "。", "。"))
    return merged or [(text if text.endswith(("。", "！", "？")) else text + "。", "。")]


def tight_cut_breaths(
    wav: np.ndarray,
    sr: int,
    max_pause_sec: float = 0.095,
    kept_pause_sec: float = 0.035,
) -> np.ndarray:
    """Editor-grade breath & dead-air trimmer (`自動剪氣口`) matching @unicorn-roar's 89% zero-gap pacing."""
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    win = int(0.012 * sr)
    if len(wav) < win * 10:
        return wav

    n_wins = len(wav) // win
    frames = wav[: n_wins * win].reshape(n_wins, win)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    active_rms = float(np.percentile(rms, 75))
    silence_thresh = max(0.0045, active_rms * 0.065)
    is_silent = rms < silence_thresh

    # Trim leading/trailing silence down to 25ms
    active_indices = np.where(~is_silent)[0]
    if len(active_indices) == 0:
        return wav
    first_act = max(0, active_indices[0] - 2)
    last_act = min(n_wins, active_indices[-1] + 3)

    max_silent_wins = max(2, int(round(max_pause_sec / 0.012)))
    keep_silent_wins = max(1, int(round(kept_pause_sec / 0.012)))
    xfade = min(int(0.006 * sr), win // 2)

    pieces: list[np.ndarray] = []
    i = first_act
    while i < last_act:
        if not is_silent[i]:
            j = i + 1
            while j < last_act and not is_silent[j]:
                j += 1
            pieces.append(wav[i * win : j * win])
            i = j
        else:
            j = i + 1
            while j < last_act and is_silent[j]:
                j += 1
            run_len = j - i
            if run_len <= max_silent_wins:
                pieces.append(wav[i * win : j * win])
            else:
                pieces.append(wav[i * win : (i + keep_silent_wins) * win])
            i = j

    if not pieces:
        return wav

    # Smooth 6ms crossfade join to prevent any click artifacts
    out = pieces[0]
    for nxt in pieces[1:]:
        if len(out) > xfade and len(nxt) > xfade and xfade > 4:
            fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
            overlap = out[-xfade:] * fade_out + nxt[:xfade] * fade_in
            out = np.concatenate([out[:-xfade], overlap, nxt[xfade:]])
        else:
            out = np.concatenate([out, nxt])
    return out


def align_phrases_to_audio(
    wav: np.ndarray,
    sr: int,
    phrases: list[str],
) -> list[dict]:
    """Snap subtitle transitions onto natural micro-valleys with zero gap between cues."""
    total_dur = len(wav) / float(sr)
    if not phrases:
        return []
    if len(phrases) == 1:
        return [{"start": 0.0, "end": round(total_dur, 3), "text": phrases[0]}]

    hop = int(0.015 * sr)
    n_frames = max(1, len(wav) // hop)
    trimmed = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)

    def _spoken_wt(p: str) -> float:
        norm = _normalize_for_cosy_tts(p, use_pinyin_hotfix=False)
        sp = re.sub(r"[\s，,。！？!?；;：:、]", "", norm)
        eng = re.findall(r"[A-Za-z]+", sp)
        eng_syl = sum(float(len(w)) if (w.isupper() and len(w) <= 5) else 1.4 for w in eng)
        cjk = re.sub(r"[A-Za-z]+", "", sp)
        return max(1.5, float(len(cjk)) + eng_syl)

    weights = np.array([_spoken_wt(p) for p in phrases], dtype=np.float64)
    cum_ratios = np.cumsum(weights) / np.sum(weights)

    boundaries = [0.0]
    for r in cum_ratios[:-1]:
        ideal_frame = int(r * n_frames)
        win_lo = max(1, ideal_frame - 11)
        win_hi = min(n_frames - 1, ideal_frame + 11)
        if win_hi > win_lo:
            valley_offset = int(np.argmin(rms[win_lo:win_hi]))
            snap_sec = (win_lo + valley_offset) * 0.015
        else:
            snap_sec = float(r) * total_dur
        snap_sec = max(boundaries[-1] + 0.32, min(total_dur - 0.28, snap_sec))
        boundaries.append(snap_sec)
    boundaries.append(total_dur)

    return [
        {"start": round(boundaries[i], 3), "end": round(boundaries[i + 1], 3), "text": p}
        for i, p in enumerate(phrases)
    ]


def _normalize_shared_tts_core(text: str, extra_lexicon: list[tuple[str, str]]) -> str:
    import cn2an

    zhu_words = (
        "顯著", "著名", "著作", "著稱", "著手", "著重", "著陸", "著落",
        "執著", "附著", "衣著", "著想", "著迷", "著急", "著火", "著涼",
    )
    shared_lexicon = [
        ("調合油", "調和油"), ("調合", "調和"), ("過分", "過份"), ("CP值", "C P值"),
        ("Look at my eyes", ""), ("look at my eyes", ""),
        ("Threads", "脆"), ("Omega-3", "歐米茄三"), ("Omega3", "歐米茄三"), ("omega-3", "歐米茄三"),
        ("CXS 33-1981標準", "三十三號標準"), ("CXS 33-1981規範", "三十三號規範"),
        ("CXS 33-1981", "三十三號規範"), ("CXS", "國際標準"),
        ("聯合國Codex", "聯合國食品法典"), ("國際Codex", "國際食品法典"),
        ("Codex標準", "國際法典標準"), ("Codex分級", "國際法典分級"),
        ("Codex規範", "國際法典規範"), ("Codex", "國際食品法典"),
        ("Yahoo奇摩", "雅虎奇摩"), ("Yahoo", "雅虎"),
        ("UDN", "聯合新聞網"), ("CNA", "中央社"),
        ("OECD", "經合組織"), ("IMF", "國際貨幣基金"), ("WTO", "世貿組織"), ("PPP", "購買力平價"),
        ("Gini係數", "吉尼係數"), ("Gini", "吉尼"), ("OURs都市改革組織", "都市改革組織"), ("OURs", "都市改革組織"),
        ("日本JAS", "日本農林標準"), ("JAS", "日本農林標準"), ("IOC", "國際橄欖油理事會"), ("FDA", "食藥署"),
        ("100%", "百分之百"),
    ]
    out = re.sub(r"[（(][A-Za-z0-9\s,\-\./&]+[)）]", "", text.strip())
    for src, dst in shared_lexicon:
        out = out.replace(src, dst)
    for src, dst in extra_lexicon:
        out = out.replace(src, dst)

    phs: dict[str, str] = {}
    for i, zw in enumerate(zhu_words):
        if zw in out:
            k = f"__ZHU{i}__"
            phs[k] = zw
            out = out.replace(zw, k)
    out = out.replace("著", "着")
    for k, zw in phs.items():
        out = out.replace(k, zw)

    out = out.replace("〇", "零")
    out = out.replace("NT$", "新台幣").replace("US$", "美金").replace("$", "元")
    out = out.replace("±", "正負").replace("≠", "不等於").replace("≥", "大於等於").replace("≤", "小於等於")
    _cn_num = r"[零一二三四五六七八九十百千萬兩點]+"
    out = re.sub(rf"({_cn_num})\s*[%％]\s*[~～\-－至到]\s*({_cn_num})\s*[%％]", r"百分之\1到百分之\2", out)
    out = re.sub(rf"({_cn_num})\s*[~～\-－至到]\s*({_cn_num})\s*[%％]", r"百分之\1到\2", out)
    out = re.sub(rf"({_cn_num})\s*[%％]", r"百分之\1", out)
    out = re.sub(
        r"(\d+(?:\.\d+)?)\s*[~～\-－至到]\s*(\d+(?:\.\d+)?)\s*[%％]",
        lambda m: f"百分之{cn2an.an2cn(m.group(1))}到{cn2an.an2cn(m.group(2))}",
        out,
    )
    out = re.sub(
        r"(\d+(?:\.\d+)?)\s*[%％]",
        lambda m: "百分之百" if m.group(1) == "100" else "百分之" + cn2an.an2cn(m.group(1)),
        out,
    )
    out = re.sub(r"(?<!\d)([1-9])\s*/\s*([2-9]|10|100)(?!\d)", lambda m: f"{cn2an.an2cn(m.group(2))}分之{cn2an.an2cn(m.group(1))}", out)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[~～\-－]\s*(\d+(?:\.\d+)?)", r"\1到\2", out)
    digits_map = str.maketrans("0123456789", "零一二三四五六七八九")
    out = re.sub(r"(?<!\d)(19\d{2}|20\d{2})年", lambda m: m.group(1).translate(digits_map) + "年", out)
    out = re.sub(
        r"(?<!\d)(19\d{2}|20[0-3]\d)(?!\d|[年萬千百億元人件戶度倍%％.])",
        lambda m: m.group(1).translate(digits_map),
        out,
    )
    out = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", out)
    out = re.sub(r"\d+(?:\.\d+)?", lambda m: cn2an.an2cn(m.group(0)), out)
    out = re.sub(
        r"(?<![一二三四五六七八九十百千萬億第零點])二([萬千百個件罐瓶種倍成次家款桶層幕條項年天週歲])",
        r"兩\1",
        out,
    )
    out = out.replace("兩年級", "二年級")
    out = re.sub(r"[「」『』《》【】]", "", out)
    out = re.sub(r"[—…]+", "，", out)
    out = re.sub(r"[，,、；;：:]{2,}", "，", out)
    return out


def _normalize_for_cosy_tts(
    text: str,
    use_pinyin_hotfix: bool = True,
    preserve_clause_comma: bool = False,
    keep_traditional: bool = False,
) -> str:
    """CosyVoice3 Qwen-BPE & native `[pinyin]` normalizer (zero F5 spaced acronyms or fake homophone chars)."""
    from opencc import OpenCC

    cc_tw2s = OpenCC("tw2s")
    cosy_lexicon = [
        ("C P值", "CP值"),
        ("QR Code", "QR扣"),
        ("硬拗", "硬凹"),
        ("拗不過", "凹不過"),
        ("強拗", "強凹"),
        ("視頻", "影片"),
        ("軟件", "軟體"),
        ("信息", "資訊"),
    ]
    pinyin_hotfixes = [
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
        ("年撒", "年[s][ǎ]"), ("撒錢", "[s][ǎ]錢"), ("撒幣", "[s][ǎ]幣"), ("大撒", "大[s][ǎ]"), ("撒三百", "[s][ǎ]三百"),
        ("微調", "[w][éi]調"), ("微小", "[w][éi]小"), ("微弱", "[w][éi]弱"), ("微妙", "[w][éi]妙"), ("微幅", "[w][éi]幅"), ("微薄", "[w][éi]薄"), ("微量", "[w][éi]量"),
        ("危機", "[w][éi]機"), ("危險", "[w][éi]險"), ("危害", "[w][éi]害"), ("危及", "[w][éi]及"),
        ("星期", "星[q][í]"), ("長期", "長[q][í]"), ("短期", "短[q][í]"), ("近期", "近[q][í]"), ("期間", "[q][í]間"), ("期待", "[q][í]待"),
        ("期限", "[q][í]限"), ("到期", "到[q][í]"), ("預期", "預[q][í]"), ("同期", "同[q][í]"), ("空窗期", "空窗[q][í]"), ("分期", "分[q][í]"),
        ("定期", "定[q][í]"), ("初期", "初[q][í]"), ("後期", "後[q][í]"), ("過期", "過[q][í]"), ("時期", "時[q][í]"), ("日期", "日[q][í]"),
        ("研究", "研[j][iù]"), ("追究", "追[j][iù]"), ("終究", "終[j][iù]"), ("講究", "講[j][iù]"), ("究竟", "[j][iù]竟"),
        ("成績", "成[j][ī]"), ("績效", "[j][ī]效"), ("業績", "業[j][ī]"), ("政績", "政[j][ī]"), ("戰績", "戰[j][ī]"), ("功績", "功[j][ī]"),
        ("攻擊", "攻[j][í]"), ("打擊", "打[j][í]"), ("衝擊", "衝[j][í]"), ("目擊", "目[j][í]"), ("突擊", "突[j][í]"), ("點擊", "點[j][í]"),
        ("暫時", "[zh][àn]時"), ("暫停", "[zh][àn]停"), ("暫緩", "[zh][àn]緩"), ("短暫", "短[zh][àn]"),
        ("潛在", "[q][iǎn]在"), ("潛力", "[q][iǎn]力"), ("潛規則", "[q][iǎn]規則"),
        ("液體", "[y][ì]體"), ("汁液", "汁[y][ì]"), ("血液", "血[y][ì]"), ("溶液", "溶[y][ì]"),
        ("攜帶", "[x][ī]帶"), ("攜手", "[x][ī]手"),
        ("下載", "下[z][ǎi]"), ("刊載", "刊[z][ǎi]"), ("記載", "記[z][ǎi]"),
        ("虛偽", "虛[w][èi]"), ("偽造", "[w][èi]造"),
        # Anti-Beijing neutral-tone swallowing (`防北京輕聲吞音` — full Taiwanese second-syllable tone)
        ("我們", "我[m][én]"),
        ("漂亮", "漂[l][iàng]"), ("知道", "知[d][ào]"), ("東西", "東[x][ī]"), ("事情", "事[q][íng]"), ("地方", "地[f][āng]"),
        ("關係", "關[x][ì]"), ("消息", "消[x][í]"), ("休息", "休[x][í]"), ("便宜", "[p][ián][y][í]"), ("清楚", "清[ch][ǔ]"),
        ("告訴", "告[s][ù]"), ("明白", "明[b][ái]"), ("喜歡", "喜[h][uān]"), ("認識", "認[sh][ì]"), ("麻煩", "麻[f][án]"),
        ("客氣", "客[q][ì]"), ("過去", "過[q][ù]"), ("仔細", "仔[x][ì]"), ("先生", "先[sh][ēng]"),
    ]
    out = _normalize_shared_tts_core(text, cosy_lexicon)
    if keep_traditional:
        out = out.replace("点", "點").replace("亿", "億").replace("万", "萬")
        if use_pinyin_hotfix:
            for src_w, dst_pin in sorted(pinyin_hotfixes, key=lambda kv: len(kv[0]), reverse=True):
                if src_w in out:
                    out = out.replace(src_w, dst_pin)
    else:
        pin_phs: dict[str, str] = {}
        if use_pinyin_hotfix:
            for idx, (src_w, dst_pin) in enumerate(sorted(pinyin_hotfixes, key=lambda kv: len(kv[0]), reverse=True)):
                if src_w in out:
                    ph = f"__CPIN{idx}__"
                    pin_phs[ph] = cc_tw2s.convert(dst_pin)
                    out = out.replace(src_w, ph)
        out = cc_tw2s.convert(out)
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
        for ph, dst_pin in pin_phs.items():
            out = out.replace(ph, dst_pin)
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


def _normalize_for_breezy_tts(
    text: str,
    preserve_clause_comma: bool = False,
) -> str:
    """Normalize Taiwan Traditional Chinese script for `MediaTek-Research/BreezyVoice-300M` + Taiwan `g2pW`."""
    breezy_lexicon = [
        ("C P值", "CP值"),
        ("QR Code", "QR扣"),
        ("硬拗", "硬凹"),
        ("拗不過", "凹不過"),
        ("強拗", "強凹"),
        ("視頻", "影片"),
        ("軟件", "軟體"),
        ("信息", "資訊"),
        ("TIWA", "台灣國際勞工協會"),
        ("Zack", "札克"),
    ]
    out = _normalize_shared_tts_core(text, breezy_lexicon)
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


def _apply_breezy_bopomofo(text: str, bv_si, bopomofo_conv) -> str:
    """Run Taiwan g2pW polyphone Bopomofo tagging + explicit hotfixes for rare Taiwanese words."""
    out = bv_si.get_bopomofo_rare(text, bopomofo_conv)
    for pat, repl in (
        (r"停歇(?!\[)", "停歇[:ㄒㄧㄝ1]"),
        (r"(?<=年)撒(?!\[)", "撒[:ㄙㄚ3]"),
        (r"撒(?=錢|幣|三百)(?!\[)", "撒[:ㄙㄚ3]"),
    ):
        out = re.sub(pat, repl, out)
    return out


def split_into_breezy_sentences(raw_zhtw: str, max_len: int = 62) -> list[str]:
    """Split narration into 12-62 char natural Taiwan Mandarin sentences (peak stability for BreezyVoice-300M)."""
    raw_zhtw = _to_zhtw(raw_zhtw).strip()
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", raw_zhtw) if p.strip()]
    if not parts:
        return [raw_zhtw] if raw_zhtw else []

    merged: list[str] = []
    buf = ""
    for p in parts:
        cand = buf + p
        if len(cand) >= 12 or len(cand) > 54:
            merged.append(cand)
            buf = ""
        else:
            buf = cand
    if buf:
        if merged and len(merged[-1]) + len(buf) <= 60:
            merged[-1] += buf
        else:
            merged.append(buf)

    def _split_long(s: str) -> list[str]:
        if len(s) <= max_len or "，" not in s:
            return [s]
        commas = [m.start() for m in re.finditer("，", s)]
        mid = len(s) // 2
        best_c = min(commas, key=lambda pos: abs(pos - mid))
        if 14 <= best_c <= len(s) - 14:
            return _split_long(s[: best_c + 1].strip()) + _split_long(s[best_c + 1 :].strip())
        return [s]

    out: list[str] = []
    for sent in merged:
        out.extend(_split_long(sent))
    return [x for x in out if x]


def _normalize_for_tw_tts(text: str) -> str:
    """Legacy F5-TTS normalizer (`rjieba` + `pypinyin` workarounds)."""
    from opencc import OpenCC

    cc_tw2s = OpenCC("tw2s")
    f5_lexicon = [
        ("硬拗", "硬凹"), ("拗不過", "凹不過"), ("強拗", "強凹"),
        ("垃圾", "樂色"), ("角色", "腳色"), ("曝光", "鋪光"),
        ("CP值", "西批值"), ("C P值", "西批值"), ("QR Code", "Q R 扣"),
        ("TVBS", "T V B S "), ("KPI", " K P I "), ("SOP", " S O P "),
        ("GDP", " G D P "), ("CPI", " C P I "), ("CNS", " C N S "), ("APP", " A P P "),
    ]
    out = _normalize_shared_tts_core(text, f5_lexicon)
    out = cc_tw2s.convert(out)
    out = re.sub(r"\s+", " ", out).strip()
    out = out.rstrip("，,、；;：:")
    if out and out[-1] not in "。！？!?":
        out += "。"
    return out


def split_into_cosy_sentences(raw_zhtw: str) -> list[str]:
    """Split narration for `Fun-CosyVoice3` ONLY on true sentence-ending punctuation (`。！？；`).

    - NEVER chops standard (<110 char) sentences mid-clause at commas `，` and NEVER turns commas into periods!
    - Preserves CosyVoice3's natural internal comma pitch-suspension & cross-clause prosody.
    """
    raw_zhtw = _to_zhtw(raw_zhtw).strip()
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", raw_zhtw) if p.strip()]
    if not parts:
        return [raw_zhtw] if raw_zhtw else []

    merged: list[str] = []
    buf = ""
    for p in parts:
        cand = buf + p
        if len(cand) >= 14 or len(cand) > 85:
            merged.append(cand)
            buf = ""
        else:
            buf = cand
    if buf:
        if merged and len(merged[-1]) + len(buf) <= 88:
            merged[-1] += buf
        else:
            merged.append(buf)

    out: list[str] = []
    for sent in merged:
        # Only split extreme >110-char run-ons at a midpoint comma, keeping the trailing `，` intact!
        if len(sent) > 110 and "，" in sent:
            commas = [m.start() for m in re.finditer("，", sent)]
            mid = len(sent) // 2
            best_c = min(commas, key=lambda pos: abs(pos - mid))
            if 24 <= best_c <= len(sent) - 24:
                out.append(sent[: best_c + 1])
                out.append(sent[best_c + 1 :].strip())
                continue
        out.append(sent)
    return out


def split_into_full_sentences(raw_zhtw: str) -> list[str]:
    """Split scene narration into 22-58 char spoken sentences so F5-TTS duration predictor never collapses short words."""
    raw_zhtw = _to_zhtw(raw_zhtw).strip()
    parts = re.split(r"(?<=[。！？!?])", raw_zhtw)
    merged: list[str] = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        cand = buf + p
        if len(cand) >= 22:
            merged.append(cand)
            buf = ""
        else:
            buf = cand
    if buf:
        if merged and len(buf) < 16:
            merged[-1] += buf
        else:
            merged.append(buf)

    balanced: list[str] = []
    for sent in (merged or [raw_zhtw]):
        if len(sent) > 58 and "，" in sent:
            commas = [m.start() for m in re.finditer("，", sent)]
            mid = len(sent) // 2
            best_c = min(commas, key=lambda pos: abs(pos - mid))
            if 18 <= best_c <= len(sent) - 18:
                balanced.append(sent[: best_c + 1])
                balanced.append(sent[best_c + 1 :].strip())
                continue
        balanced.append(sent)
    return balanced


def _trim_edge_silence_only(wav: np.ndarray, sr: int, strip_onset_bleed: bool = True) -> np.ndarray:
    """Trim leading/trailing dead air AND strip any F5-TTS reference-boundary onset filler blip (`呃`)."""
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    w = wav.astype(np.float32)
    win = int(0.012 * sr)
    n_w = len(w) // win
    if n_w < 8:
        return w
    rms = np.sqrt(np.mean(w[: n_w * win].reshape(n_w, win) ** 2, axis=1) + 1e-12)
    p75 = float(np.percentile(rms, 75))
    thresh = max(0.0028, p75 * 0.042)
    act = np.where(rms > thresh)[0]
    if len(act) == 0:
        return w

    first_idx = int(act[0])
    # Detect & strip short (<96ms = 8 frames) reference vowel-bleed island followed by >=36ms dip at start
    if strip_onset_bleed and n_w > first_idx + 14:
        j = first_idx
        while j < min(n_w, first_idx + 9) and rms[j] > thresh * 1.15:
            j += 1
        island_wins = j - first_idx
        if 1 <= island_wins <= 7:
            dip_slice = rms[j : min(n_w, j + 5)]
            rest_slice = rms[min(n_w - 1, j + 3) : min(n_w, j + 20)]
            if len(dip_slice) >= 3 and len(rest_slice) >= 4:
                if float(np.min(dip_slice)) < p75 * 0.14 and float(np.max(rest_slice)) > p75 * 0.45:
                    next_act = np.where(rms[j + 2 :] > thresh * 1.25)[0]
                    if len(next_act) > 0:
                        first_idx = j + 2 + int(next_act[0])

    s0 = max(0, (first_idx - 1) * win)
    s1 = min(len(w), (int(act[-1]) + 3) * win)
    trimmed = w[s0:s1].copy()
    fade_in = min(int(0.008 * sr), len(trimmed) // 8)
    fade_out = min(int(0.012 * sr), len(trimmed) // 8)
    if fade_in > 4:
        trimmed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 4:
        trimmed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return trimmed


def master_narration_audio(
    wav: np.ndarray,
    sr: int,
    target_lufs: float = -13.0,
    trim_edges: bool = True,
) -> np.ndarray:
    """Master natural unchopped cloned voice to `-13.0 LUFS` broadcast loudness without shifting timestamps."""
    if trim_edges:
        wav = _trim_edge_silence_only(wav, sr)
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(wav)
        if np.isfinite(loudness):
            gain_db = target_lufs - loudness
            wav = wav * float(10.0 ** (gain_db / 20.0))
    except Exception:
        rms = float(np.sqrt(np.mean(wav**2)) + 1e-9)
        wav = wav * (0.215 / rms)

    abs_w = np.abs(wav)
    knee = 0.86
    over = np.maximum(0.0, abs_w - knee)
    compressed = np.where(abs_w > knee, knee + 0.12 * np.tanh(over / 0.12), abs_w)
    wav = np.sign(wav) * compressed
    return wav.astype(np.float32)


def _extract_json_block(raw: str) -> dict:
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


def _chat_messages(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 3400,
    temperature: float = 0.52,
) -> str:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.10,
            do_sample=True,
        )
    out_ids = gen_ids[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(out_ids, skip_special_tokens=True)


def _chat_once(
    model,
    tokenizer,
    system: str,
    user: str,
    max_new_tokens: int = 3400,
    temperature: float = 0.52,
) -> str:
    return _chat_messages(
        model,
        tokenizer,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def _dedup_scenes_by_ngrams(
    scenes: list[dict],
    global_ngrams: list[set[str]],
    threshold: float = 0.55,
) -> list[dict]:
    kept: list[dict] = []
    local_seen = list(global_ngrams)
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        nar = str(sc.get("narration") or "").strip()
        cjk = "".join(re.findall(r"[\u4e00-\u9fff0-9]", nar))
        if len(cjk) < 16:
            continue
        ng = {cjk[k : k + 5] for k in range(max(1, len(cjk) - 4))}
        if any(
            len(ng & prev) / max(1, min(len(ng), len(prev))) > threshold
            for prev in local_seen
        ):
            continue
        local_seen.append(ng)
        kept.append(sc)
    return kept


def task_llm_generate(req_path: Path, out_path: Path) -> None:
    import os
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    req = json.loads(req_path.read_text(encoding="utf-8"))
    free_bytes, _ = torch.cuda.mem_get_info(0)
    free_gib = free_bytes / (1024**3)
    for _ in range(9):
        if free_gib >= 11.5:
            break
        print(f"[VRAM GUARD] {free_gib:.1f} GiB free; waiting 10s for sibling burst to clear...", flush=True)
        time.sleep(10.0)
        free_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)

    if free_gib >= 23.5:
        model_id = req.get("model") or "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"
    elif free_gib >= 11.5:
        print(f"[VRAM GUARD] {free_gib:.1f} GiB free; using cached 14B-bnb-4bit on GPU", flush=True)
        model_id = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
    else:
        print(f"[VRAM GUARD] {free_gib:.1f} GiB free; using compact 7B-bnb-4bit on GPU", flush=True)
        model_id = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    if "passes" in req:
        pass_outputs = []
        prior_points: list[str] = []
        global_ngrams: list[set[str]] = []
        for idx, p in enumerate(req["passes"]):
            pid = p["id"]
            min_cjk = int(p.get("min_cjk_chars", 0))
            is_short_pass = pid == "short_promo_pass"
            anti_repeat = ""
            if prior_points and p.get("inject_prior_summary", True):
                anti_repeat = (
                    "\n\n【前序幕次已講過之論點與案例（本幕嚴禁重複相同句子或同一數據，必須推進全新視角）】：\n"
                    + "\n".join(f"- {pt}" for pt in prior_points[-6:])
                )
            user_msg = p["user"] + anti_repeat
            raw = _chat_once(
                model,
                tokenizer,
                p["system"],
                user_msg,
                max_new_tokens=int(p.get("max_new_tokens", 3500)),
                temperature=float(p.get("temperature", 0.52)),
            )

            if min_cjk > 0:
                try:
                    parsed_obj = _extract_json_block(raw)
                except Exception:
                    raw = _chat_once(
                        model,
                        tokenizer,
                        p["system"],
                        user_msg + "\n請嚴格只輸出合法閉合的 JSON 物件。",
                        max_new_tokens=3600,
                        temperature=0.42,
                    )
                    parsed_obj = _extract_json_block(raw)

                ref_ngrams = [] if is_short_pass else global_ngrams
                parsed_obj["scenes"] = _dedup_scenes_by_ngrams(
                    parsed_obj.get("scenes", []), ref_ngrams
                )

                for attempt_idx in range(4):
                    scenes = parsed_obj.get("scenes", [])
                    nar_text = "".join(sc.get("narration", "") for sc in scenes)
                    cjk_len = len(re.findall(r"[\u4e00-\u9fff]", nar_text))
                    if cjk_len >= min_cjk:
                        break
                    deficit = min_cjk - cjk_len
                    extra_n = max(2, min(4, (deficit // 110) + 1))
                    assistant_so_far = json.dumps({"scenes": scenes}, ensure_ascii=False)
                    cont_prompt = (
                        f"目前本幕不重複有效字數為 {cjk_len} 字，距離目標 {min_cjk} 字還差 {deficit} 字。\n"
                        f"請緊接上述最後一段往深處推進（例如：拆解不同來源編號 S2..S14 的具體法條門檻、抽驗違規案例金額、跨國分級差異或消費者實測算術），"
                        f"嚴禁重寫或改寫上面已經出現過的任何句子！\n"
                        f"請只輸出**新增的 {extra_n} 個全新場景**（每段 `narration` 寫滿 115～140 字，視覺模式交替使用 `news_portal`, `official_gov_doc`, `product_comparison`, `netizen_comments`, `kinetic_black`, `ai_scene`），"
                        f"格式：`{{\"scenes\": [...]}}`。"
                    )
                    cont_raw = _chat_messages(
                        model,
                        tokenizer,
                        [
                            {"role": "system", "content": p["system"]},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": assistant_so_far},
                            {"role": "user", "content": cont_prompt},
                        ],
                        max_new_tokens=2600,
                        temperature=0.56 + 0.04 * attempt_idx,
                    )
                    try:
                        cont_obj = _extract_json_block(cont_raw)
                        if cont_obj.get("scenes"):
                            merged = scenes + cont_obj["scenes"]
                            parsed_obj["scenes"] = _dedup_scenes_by_ngrams(merged, ref_ngrams)
                    except Exception:
                        continue

                if not is_short_pass:
                    for sc in parsed_obj.get("scenes", []):
                        cjk_s = "".join(re.findall(r"[\u4e00-\u9fff0-9]", str(sc.get("narration") or "")))
                        if len(cjk_s) >= 16:
                            global_ngrams.append({cjk_s[k : k + 5] for k in range(max(1, len(cjk_s) - 4))})
                raw = json.dumps(parsed_obj, ensure_ascii=False)

            try:
                obj = _extract_json_block(raw)
                scs = obj.get("scenes", [])
                if scs:
                    prior_points.append(
                        f"{pid}: " + " / ".join(sc.get("narration", "")[:30] for sc in scs[:3])
                    )
            except Exception:
                pass
            pass_outputs.append({"id": pid, "content": raw})
            print(f"[32B PASS {idx+1}/{len(req['passes'])}] {pid} complete", flush=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"ok": True, "model": model_id, "passes": pass_outputs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        content = _chat_once(
            model,
            tokenizer,
            req["system"],
            req["user"],
            max_new_tokens=int(req.get("max_new_tokens", 4000)),
            temperature=float(req.get("temperature", 0.5)),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"ok": True, "model": model_id, "content": content}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def _try_load_breezy_engine(pack_dir: Path, device: str, manifest: dict | None = None):
    """Load Taiwan MediaTek-Research/BreezyVoice-300M + g2pW with pre-cached speaker prompt features."""
    import os as _os
    import sys as _sys
    import types as _types

    if _os.environ.get("UNICORN_DISABLE_BREEZY", "0").strip() == "1":
        return None
    breezy_cfg = (manifest or {}).get("breezyvoice") or {}
    if not breezy_cfg.get("enabled", False):
        return None

    repo_root = Path(__file__).resolve().parents[1]
    breezy_repo = Path(_os.environ.get("BREEZYVOICE_REPO", breezy_cfg.get("repo_dir", "breezyvoice_repo")))
    breezy_model_dir = Path(_os.environ.get("BREEZYVOICE_MODEL_DIR", breezy_cfg.get("model_dir", "BreezyVoice-300M")))
    if not breezy_repo.is_absolute() and not breezy_repo.exists():
        breezy_repo = repo_root / breezy_repo
    if not breezy_model_dir.is_absolute() and not breezy_model_dir.exists():
        breezy_model_dir = repo_root / breezy_model_dir
    if not (breezy_repo / "single_inference.py").exists() or not (breezy_model_dir / "hift.pt").exists():
        return None

    prompt_wav = pack_dir / str(breezy_cfg.get("prompt_wav") or "prompt_hybrid_5050_24k.wav")
    if not prompt_wav.exists():
        return None
    prompt_txt = str(
        breezy_cfg.get("prompt_text_zhtw")
        or "所以他就是會有矛盾現象，蔣勳老師講話非常地溫暖。過去講到歐洲的整個整合，兩個指標嘛。"
    )

    _os.environ["MPLBACKEND"] = "Agg"
    import torch
    import torchaudio as _ta

    def _safe_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None, buffer_size=4096, backend=None):
        frames = num_frames if (num_frames is not None and num_frames > 0) else -1
        data, sr_v = sf.read(str(uri), start=frame_offset, frames=frames, dtype="float32", always_2d=True)
        arr = data.T.copy() if channels_first else data.copy()
        return torch.from_numpy(arr), int(sr_v)

    _ta.load = _safe_load
    if not hasattr(_ta, "set_audio_backend"):
        _ta.set_audio_backend = lambda *a, **kw: None

    # Lightweight identity shim for legacy WeTextProcessing (`tn.*`) since we perform pure zh-TW + g2pW directly
    if "tn" not in _sys.modules:
        class _PassNorm:
            def __init__(self, *a, **kw):
                pass

            def normalize(self, text):
                return text

        for mod_name in ("tn", "tn.chinese", "tn.chinese.normalizer", "tn.english", "tn.english.normalizer"):
            m = _types.ModuleType(mod_name)
            if mod_name.endswith("normalizer"):
                m.Normalizer = _PassNorm
            _sys.modules[mod_name] = m

    for p_add in (str(breezy_repo), str(breezy_repo / "third_party/Matcha-TTS")):
        if p_add not in _sys.path:
            _sys.path.insert(0, p_add)

    from g2pw import G2PWConverter
    import single_inference as bv_si

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cosy = bv_si.CustomCosyVoice(str(breezy_model_dir))
    g2pw_conv = G2PWConverter()

    # Pre-extract and cache exact Breezy 1 speaker prompt features ONCE at startup (~2x faster inference!)
    p_16k = bv_si.load_wav(str(prompt_wav), 16000)
    p_norm = _normalize_for_breezy_tts(prompt_txt, preserve_clause_comma=False)
    p_bop = _apply_breezy_bopomofo(p_norm, bv_si, g2pw_conv)
    p_tok, p_tok_len = cosy.frontend._extract_text_token(p_bop)
    p_22k = _ta.transforms.Resample(orig_freq=16000, new_freq=22050)(p_16k)
    p_feat, p_feat_len = cosy.frontend._extract_speech_feat(p_22k)
    p_sp_tok, p_sp_tok_len = cosy.frontend._extract_speech_token(p_16k)
    p_emb = cosy.frontend._extract_spk_embedding(p_16k)

    return {
        "cosy": cosy,
        "bv_si": bv_si,
        "g2pw": g2pw_conv,
        "engine_id": str(breezy_cfg.get("engine_id") or "breezyvoice_300m_5050"),
        "sr": 22050,
        "prompt_inputs": {
            "prompt_text": p_tok,
            "prompt_text_len": p_tok_len,
            "llm_prompt_speech_token": p_sp_tok,
            "llm_prompt_speech_token_len": p_sp_tok_len,
            "flow_prompt_speech_token": p_sp_tok,
            "flow_prompt_speech_token_len": p_sp_tok_len,
            "prompt_speech_feat": p_feat,
            "prompt_speech_feat_len": p_feat_len,
            "llm_embedding": p_emb,
            "flow_embedding": p_emb,
        },
    }


def _try_load_cosy3_hybrid_engine(pack_dir: Path, device: str, manifest: dict | None = None):
    """Load Fun-CosyVoice3-0.5B-2512 + 50:50 Flow adapter + 4-role SLERP spk2info when available."""
    import os as _os
    import sys as _sys
    _os.environ["MPLBACKEND"] = "Agg"
    import torch
    import torchaudio as _ta

    spk_pt = pack_dir / "hedgehog_cosy3_spk2info.pt"
    if not spk_pt.exists():
        return None
    cosy_repo = Path(_os.environ.get("COSYVOICE_REPO", "cosyvoice_repo"))
    cosy_model_dir = Path(_os.environ.get("COSYVOICE_MODEL_DIR", "Fun-CosyVoice3-0.5B-2512"))
    repo_root = Path(__file__).resolve().parents[1]
    if not cosy_repo.is_absolute() and not cosy_repo.exists():
        cosy_repo = repo_root / cosy_repo
    if not cosy_model_dir.is_absolute() and not cosy_model_dir.exists():
        cosy_model_dir = repo_root / cosy_model_dir
    if not (cosy_repo / "cosyvoice/cli/cosyvoice.py").exists() or not (cosy_model_dir / "hift.pt").exists():
        return None

    def _safe_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None, buffer_size=4096, backend=None):
        frames = num_frames if (num_frames is not None and num_frames > 0) else -1
        data, sr_v = sf.read(str(uri), start=frame_offset, frames=frames, dtype="float32", always_2d=True)
        arr = data.T.copy() if channels_first else data.copy()
        return torch.from_numpy(arr), int(sr_v)

    _ta.load = _safe_load
    for p_add in (str(cosy_repo), str(cosy_repo / "third_party/Matcha-TTS")):
        if p_add not in _sys.path:
            _sys.path.insert(0, p_add)
    from cosyvoice.cli.cosyvoice import AutoModel
    from cosyvoice.utils.common import nucleus_sampling, random_sampling

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cosy = AutoModel(model_dir=str(cosy_model_dir), fp16=False)
    # CRITICAL FIX for transformers >= 4.55 (`DynamicCache` + strict `attention_mask` length):
    # Upstream `Qwen2LM.inference_wrapper` passes `masks` of shape `(1, 1, 1)` on steps i >= 1 even when
    # `past_key_values` has `past_len` cached tokens. In transformers 4.57.6, a length-1 `attention_mask`
    # masks out ALL past prompt text & speech tokens (max hidden diff ~8.43!), turning TTS into garbled audio!
    qwen_enc = cosy.model.llm.llm

    def _fixed_forward_one_step(xs, masks, cache=None):
        past_len = 0
        if cache is not None:
            if hasattr(cache, "get_seq_length"):
                past_len = int(cache.get_seq_length())
            elif isinstance(cache, (tuple, list)) and len(cache) > 0:
                past_len = int(cache[0][0].shape[2])
        total_len = past_len + int(xs.shape[1])
        if masks is not None and masks.shape[-1] == total_len:
            input_masks = masks[:, -1, :]
        else:
            input_masks = torch.ones((xs.shape[0], total_len), device=xs.device, dtype=torch.bool)
        outs = qwen_enc.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        return outs.hidden_states[-1], outs.past_key_values

    qwen_enc.forward_one_step = _fixed_forward_one_step

    # Fix upstream CosyVoice3LM stop-token bug:
    # CosyVoice3LM sets `eos_token = speech_token_size + 1` and `stop_token_ids = [speech_token_size .. +199]`,
    # but inherited `sampling_ids` only masked `speech_token_size + 0` (`sos`) and `ras_sampling` random fallback
    # sampled over all +200 stop tokens, causing occasional premature cutoffs.
    llm_mod = cosy.model.llm
    spk_tok_sz = int(llm_mod.speech_token_size)
    eos_tok_id = int(getattr(llm_mod, "eos_token", spk_tok_sz + 1))

    def _safe_cosy3_sampling_ids(weighted_scores, decoded_tokens, sampling, ignore_eos=True):
        ws = weighted_scores.clone()
        # Block non-EOS control slots (`sos`, `task_id`, `fill_token`, unused `+4..+199`) at all times
        ws[spk_tok_sz] = -float("inf")
        if ws.numel() > spk_tok_sz + 2:
            ws[spk_tok_sz + 2 :] = -float("inf")
        if ignore_eos:
            ws[eos_tok_id] = -float("inf")
        top_ids = nucleus_sampling(ws, top_p=0.8, top_k=25)
        if top_ids == eos_tok_id:
            return top_ids
        if decoded_tokens:
            win_slice = decoded_tokens[-10:]
            rep_num = sum(1 for t in win_slice if int(t) == int(top_ids))
            if rep_num >= 2:
                ws_fb = ws.clone()
                ws_fb[spk_tok_sz:] = -float("inf")
                ws_fb[top_ids] = -float("inf")
                top_ids = random_sampling(ws_fb, decoded_tokens, sampling)
        return top_ids

    llm_mod.sampling_ids = _safe_cosy3_sampling_ids
    orig_llm_inference = llm_mod.inference

    def _safe_cosy3_inference(
        text,
        text_len,
        prompt_text,
        prompt_text_len,
        prompt_speech_token,
        prompt_speech_token_len,
        embedding,
        sampling=25,
        max_token_text_ratio=20,
        min_token_text_ratio=2.5,
        uuid="",
    ):
        eff_min_ratio = max(float(min_token_text_ratio), 2.5)
        yield from orig_llm_inference(
            text=text,
            text_len=text_len,
            prompt_text=prompt_text,
            prompt_text_len=prompt_text_len,
            prompt_speech_token=prompt_speech_token,
            prompt_speech_token_len=prompt_speech_token_len,
            embedding=embedding,
            sampling=sampling,
            max_token_text_ratio=max_token_text_ratio,
            min_token_text_ratio=eff_min_ratio,
            uuid=uuid,
        )

    llm_mod.inference = _safe_cosy3_inference
    # NEVER load Mainland Putonghua `llm.rl.pt`! Instead apply our 50:50 Taiwanese Speech-Token LoRA (`cosy3_llm_tw5050_lora.pt`)!
    llm_tw_lora = pack_dir / "cosy3_llm_tw5050_lora.pt"
    if llm_tw_lora.exists():
        lora_sd = torch.load(str(llm_tw_lora), map_location="cpu", weights_only=False)
        mod_map = dict(cosy.model.llm.named_modules())
        with torch.no_grad():
            for m_name, item in lora_sd.items():
                mod = mod_map.get(m_name)
                if mod is not None and hasattr(mod, "weight"):
                    A = item["A"].float()
                    B = item["B"].float()
                    sc = float(item.get("scale", 2.0))
                    dw = (B @ A) * sc
                    mod.weight.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))
    cosy.model.llm.eval()

    orig_dec_fwd = cosy.model.flow.decoder.forward

    def _hi_res_dec_fwd(mu, mask, n_timesteps=10, temperature=1.0, spks=None, cond=None, streaming=False):
        return orig_dec_fwd(mu=mu, mask=mask, n_timesteps=16, temperature=1.0, spks=spks, cond=cond, streaming=streaming)

    cosy.model.flow.decoder.forward = _hi_res_dec_fwd

    flow_delta = pack_dir / "cosy3_flow_5050_delta.pt"
    if flow_delta.exists():
        d_sd = torch.load(str(flow_delta), map_location="cpu", weights_only=False)
        with torch.no_grad():
            for name, p in cosy.model.flow.named_parameters():
                if name in d_sd:
                    p.add_(d_sd[name].to(device=p.device, dtype=p.dtype))
    cosy.model.flow.eval()

    spk_blob = torch.load(str(spk_pt), map_location=cosy.frontend.device, weights_only=False)
    is_cosy3 = bool(spk_blob.get("is_cosy3", (cosy_model_dir / "cosyvoice3.yaml").exists()))
    use_instruct2 = bool(spk_blob.get("use_instruct2", False))
    tw_inst = str(spk_blob.get("tw_instruct_prompt", "You are a helpful assistant. 請用道地台灣口音自然表達。<|endofprompt|>"))
    use_zhtw_native = bool(spk_blob.get("use_zhtw_native", use_instruct2))
    cosy._ur_use_instruct2 = use_instruct2
    cosy._ur_tw_instruct_prompt = tw_inst
    cosy._ur_use_zhtw_native = use_zhtw_native
    if use_instruct2:
        inst_tok, inst_len = cosy.frontend._extract_text_token(tw_inst)
        cosy._ur_instruct_tok = inst_tok
        cosy._ur_instruct_len = inst_len
    for spk_key, raw_dict in spk_blob.items():
        if isinstance(raw_dict, dict) and spk_key.startswith("hedgehog_5050"):
            cosy.frontend.spk2info[spk_key] = {
                k: (v.to(cosy.frontend.device) if hasattr(v, "to") else v)
                for k, v in raw_dict.items()
            }

    # Backfill role-conditioned `hedgehog_5050:{role}` entries from clean studio anchors if missing in older spk2info
    base_info = cosy.frontend.spk2info.get("hedgehog_5050")
    if base_info is not None and manifest and manifest.get("anchors"):
        e_llm = base_info["llm_embedding"]
        e_flow = base_info["flow_embedding"]
        for anc in manifest["anchors"]:
            role_name = anc.get("role", "")
            role_key = f"hedgehog_5050:{role_name}"
            anc_wav = pack_dir / anc.get("file", "")
            if role_name and role_key not in cosy.frontend.spk2info and anc_wav.exists():
                raw_anc_txt = anc.get("text_zhtw") or anc.get("text") or ""
                norm_anc = _normalize_for_cosy_tts(raw_anc_txt, use_pinyin_hotfix=False)
                p_txt = f"You are a helpful assistant.<|endofprompt|>{norm_anc}" if is_cosy3 else norm_anc
                cosy.add_zero_shot_spk(p_txt, str(anc_wav), role_key)
                cosy.frontend.spk2info[role_key]["llm_embedding"] = e_llm
                cosy.frontend.spk2info[role_key]["flow_embedding"] = e_flow

    return cosy


def task_synthesize_voice(req_path: Path, out_dir: Path) -> None:
    import os
    import torch

    os.environ["PYTHONHASHSEED"] = "2026"
    req = json.loads(req_path.read_text(encoding="utf-8"))
    pack_dir = Path(req["voice_pack_dir"])
    manifest = json.loads((pack_dir / "voice_manifest.json").read_text(encoding="utf-8"))
    anchors_by_role = {a["role"]: a for a in manifest["anchors"]}
    default_anchor = manifest["anchors"][0]

    breezy_cfg = manifest.get("breezyvoice") or {}
    requires_breezy = (
        bool(breezy_cfg.get("enabled", False))
        and os.environ.get("UNICORN_DISABLE_BREEZY", "0").strip() != "1"
        and not bool(req.get("allow_f5_fallback", False))
    )
    requires_cosy3 = (
        (not requires_breezy)
        and (pack_dir / "hedgehog_cosy3_spk2info.pt").exists()
        and not bool(req.get("allow_f5_fallback", False))
    )
    if torch.cuda.is_available():
        free_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
        min_vram = 2.4 if requires_breezy else (3.2 if requires_cosy3 else 2.2)
        if free_gib >= min_vram:
            device = "cuda"
        else:
            print(
                f"[VRAM GUARD] {free_gib:.2f} GiB free on CUDA (< {min_vram:.1f} GiB needed); "
                f"falling back to CPU to protect sibling GPU sessions.",
                flush=True,
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            device = "cpu"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    breezy = _try_load_breezy_engine(pack_dir, device, manifest=manifest)
    if breezy is None and requires_breezy:
        raise RuntimeError(
            f"MediaTek BreezyVoice-300M voice pack enabled at {pack_dir}, but BreezyVoice runtime is unavailable on device={device}. "
            f"Refusing to silently degrade to Mainland CosyVoice3 or F5-TTS!"
        )

    cosy = None if breezy is not None else _try_load_cosy3_hybrid_engine(pack_dir, device, manifest=manifest)
    if breezy is None and cosy is None and requires_cosy3:
        raise RuntimeError(
            f"CosyVoice3 voice pack detected at {pack_dir}, but Fun-CosyVoice3 runtime is unavailable on device={device}. "
            f"Refusing to silently degrade to vanilla F5-TTS!"
        )

    if breezy is not None:
        active_engine = breezy["engine_id"]
    elif cosy is not None:
        active_engine = "cosyvoice3_5050"
    else:
        active_engine = "f5_tts"
    tts = None
    if breezy is None and cosy is None:
        from f5_tts.api import F5TTS

        tts = F5TTS(model="F5TTS_v1_Base", device=device)
    os.environ["PYTHONHASHSEED"] = "2026"

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    total = len(req["segments"])
    for idx, item in enumerate(req["segments"], 1):
        seg_id = item["id"]
        final_wav_path = out_dir / f"{seg_id}.wav"
        meta_json_path = out_dir / f"{seg_id}.meta.json"
        if final_wav_path.exists() and meta_json_path.exists():
            try:
                cached_meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
                if cached_meta.get("engine") == active_engine:
                    results.append(cached_meta)
                    continue
            except Exception:
                pass

        raw_text = _to_zhtw(item["text"].strip())
        role = item.get("voice_style", "narrative_explain")
        speed = float(item.get("speed", 0.96))
        max_chars = int(item.get("max_chars_per_line", 18))
        is_short = bool(item.get("is_short", False))
        anchor = anchors_by_role.get(role, default_anchor)
        # Never use rising-question `hook_question` style on purely declarative sentences
        if anchor["role"] == "hook_question" and "？" not in raw_text and "?" not in raw_text:
            fallback_role = "satire_punch" if ("！" in raw_text or "!" in raw_text) else "narrative_explain"
            anchor = anchors_by_role.get(fallback_role, default_anchor)
        effective_role = anchor["role"]
        ref_txt_clean = anchor["text"].strip()

        if breezy is not None:
            sentences_zhtw = split_into_breezy_sentences(raw_text, max_len=62)
        elif cosy is not None:
            sentences_zhtw = split_into_cosy_sentences(raw_text)
        else:
            sentences_zhtw = split_into_full_sentences(raw_text)
        sent_wavs: list[np.ndarray] = []
        subs: list[dict] = []
        cursor_sec = 0.0
        sr = 22050 if breezy is not None else 24000
        nfe = 32 if device == "cuda" else 16

        for c_i, sent_zhtw in enumerate(sentences_zhtw):
            if breezy is not None:
                is_comma_clause = sent_zhtw.endswith(("，", ","))
                norm_tts_txt = _normalize_for_breezy_tts(sent_zhtw, preserve_clause_comma=is_comma_clause)
                s_bop = _apply_breezy_bopomofo(norm_tts_txt, breezy["bv_si"], breezy["g2pw"])
                sr = int(breezy["sr"])
                cjk_count = len(re.findall(r"[\u4e00-\u9fff]", norm_tts_txt))
                latin_cnt = len(re.findall(r"[A-Za-z]+", norm_tts_txt))
                min_expected_dur = cjk_count * 0.145 if cjk_count >= 5 else 0.25
                max_expected_dur = max(4.2, (cjk_count + latin_cnt * 2) * 0.45 + 2.2)
                ideal_dur = max(0.6, (cjk_count + latin_cnt * 1.5) * 0.24)
                t_tok, t_len = breezy["cosy"].frontend._extract_text_token(s_bop)

                best_wav: np.ndarray | None = None
                best_err = 1e9
                for retry_i in range(3):
                    torch.manual_seed(2026 + idx * 17 + c_i * 7 + retry_i * 137)
                    out_bv = breezy["cosy"].model.inference(
                        text=t_tok,
                        text_len=t_len,
                        **breezy["prompt_inputs"],
                    )
                    wav_c = out_bv["tts_speech"].squeeze().detach().cpu().numpy().astype(np.float32)
                    cut_c = tight_cut_breaths(wav_c, sr)
                    cand_c = _trim_edge_silence_only(cut_c, sr, strip_onset_bleed=False)
                    cand_dur = len(cand_c) / float(sr)
                    err = abs(cand_dur - ideal_dur)
                    if min_expected_dur <= cand_dur <= max_expected_dur:
                        best_wav = cand_c
                        break
                    if best_wav is None or err < best_err:
                        best_wav = cand_c
                        best_err = err
                trimmed_c = best_wav if best_wav is not None else np.zeros(int(0.2 * sr), dtype=np.float32)
            elif cosy is not None:
                use_inst2 = bool(getattr(cosy, "_ur_use_instruct2", False))
                use_zhtw_nat = bool(getattr(cosy, "_ur_use_zhtw_native", False))
                is_comma_clause = sent_zhtw.endswith(("，", ","))
                norm_tts_txt = _normalize_for_cosy_tts(
                    sent_zhtw,
                    use_pinyin_hotfix=True,
                    preserve_clause_comma=is_comma_clause,
                    keep_traditional=use_zhtw_nat,
                )
                cosy_speed = float(item["cosy_speed"]) if "cosy_speed" in item else (1.03 if is_short else 1.0)
                spk_key = f"hedgehog_5050:{effective_role}"
                if spk_key not in cosy.frontend.spk2info:
                    spk_key = "hedgehog_5050"
                sr = int(cosy.sample_rate)
                cjk_count = len(re.findall(r"[\u4e00-\u9fff]", sent_zhtw))
                min_expected_dur = cjk_count * 0.145 if cjk_count >= 6 else 0.0
                trimmed_c = np.zeros(int(0.2 * sr), dtype=np.float32)
                for retry_i in range(3):
                    torch.manual_seed(2026 + idx * 10 + c_i + retry_i * 137)
                    if use_inst2:
                        # Exact train-test aligned `instruct2` mode (native zh-TW LoRA + 50:50 Flow prompt, ZERO broken LLM speech prefix!)
                        info = cosy.frontend.spk2info[spk_key]
                        t_tok, t_len = cosy.frontend._extract_text_token(norm_tts_txt)
                        model_input = {
                            "text": t_tok,
                            "text_len": t_len,
                            "prompt_text": cosy._ur_instruct_tok,
                            "prompt_text_len": cosy._ur_instruct_len,
                            "flow_prompt_speech_token": info["flow_prompt_speech_token"],
                            "flow_prompt_speech_token_len": info["flow_prompt_speech_token_len"],
                            "prompt_speech_feat": info["prompt_speech_feat"],
                            "prompt_speech_feat_len": info["prompt_speech_feat_len"],
                            "llm_embedding": info["llm_embedding"],
                            "flow_embedding": info["flow_embedding"],
                        }
                        pieces = [
                            ch["tts_speech"].squeeze().detach().cpu().numpy()
                            for ch in cosy.model.tts(**model_input, stream=False, speed=cosy_speed)
                        ]
                    else:
                        pieces = [
                            ch["tts_speech"].squeeze().detach().cpu().numpy()
                            for ch in cosy.inference_zero_shot(
                                norm_tts_txt,
                                "",
                                "",
                                zero_shot_spk_id=spk_key,
                                stream=False,
                                speed=cosy_speed,
                                text_frontend=False,
                            )
                        ]
                    wav_c = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
                    cut_c = tight_cut_breaths(np.asarray(wav_c, dtype=np.float32), sr)
                    cand_c = _trim_edge_silence_only(cut_c, sr, strip_onset_bleed=False)
                    if len(cand_c) > len(trimmed_c):
                        trimmed_c = cand_c
                    if len(trimmed_c) / float(sr) >= min_expected_dur:
                        break
            else:
                norm_tts_txt = _normalize_for_tw_tts(sent_zhtw)
                raw_wav_path = out_dir / f"{seg_id}_s{c_i}_raw.wav"
                wav_c, sr_c, _ = tts.infer(
                    ref_file=str(pack_dir / anchor["file"]),
                    ref_text=ref_txt_clean,
                    gen_text=norm_tts_txt,
                    file_wave=str(raw_wav_path),
                    nfe_step=nfe,
                    cfg_strength=2.0,
                    sway_sampling_coef=-1.0,
                    speed=speed,
                    cross_fade_duration=0.12,
                    seed=2026 + idx * 10 + c_i,
                    remove_silence=False,
                )
                os.environ["PYTHONHASHSEED"] = "2026"
                raw_wav_path.unlink(missing_ok=True)
                sr = int(sr_c)
                trimmed_c = _trim_edge_silence_only(np.asarray(wav_c, dtype=np.float32), sr, strip_onset_bleed=True)

            # Punctuation-aware natural human breathing matching @unicorn-roar 43-video pause distribution!
            if c_i < len(sentences_zhtw) - 1:
                if sent_zhtw.endswith(("？", "?", "！", "!")):
                    gap_sec = 0.14 if is_short else 0.22
                elif sent_zhtw.endswith(("，", ",", "；", ";")):
                    gap_sec = 0.08 if is_short else 0.11
                else:
                    gap_sec = 0.11 if is_short else 0.16
            else:
                gap_sec = 0.04

            full_c = np.concatenate([trimmed_c, np.zeros(int(gap_sec * sr), dtype=np.float32)])
            c_dur = len(full_c) / float(sr)

            # Align clean zh-TW subtitle phrases strictly onto `trimmed_c` speech samples, then extend final cue across gap!
            c_phrases = split_subtitle_phrases(
                sent_zhtw,
                max_chars=max_chars,
                preserve_tone_punct=True,
                join_short_pairs=not is_short,
            )
            c_subs = align_phrases_to_audio(trimmed_c, sr, c_phrases)
            if c_subs:
                c_subs[-1]["end"] = round(c_dur, 3)
            for s_item in c_subs:
                subs.append(
                    {
                        "start": round(cursor_sec + float(s_item["start"]), 3),
                        "end": round(cursor_sec + float(s_item["end"]), 3),
                        "text": s_item["text"],
                    }
                )
            sent_wavs.append(full_c)
            cursor_sec += c_dur

        combined_wav = np.concatenate(sent_wavs) if sent_wavs else np.zeros(sr, dtype=np.float32)
        # `master_narration_audio` locks integrated `-13.0 LUFS` linearly without AGC pumping or timestamp shift!
        mastered = master_narration_audio(combined_wav, sr, target_lufs=-13.0, trim_edges=False)

        total_dur = round(len(mastered) / float(sr), 3)
        for s_idx in range(len(subs) - 1):
            subs[s_idx]["end"] = subs[s_idx + 1]["start"]
        if subs:
            subs[-1]["end"] = total_dur

        tmp_24k = out_dir / f"{seg_id}_24k.wav"
        sf.write(str(tmp_24k), mastered, sr, subtype="PCM_16")
        if breezy is not None:
            # Clean MediaTek BreezyVoice-300M 22.05k->44.1k Taiwanese broadcast chain (natural warmth, crisp clarity)
            af_filter = "highpass=f=75,equalizer=f=220:t=q:w=1.2:g=0.8,equalizer=f=2800:t=q:w=1.0:g=1.6,treble=g=1.8:f=4000,alimiter=limit=0.891:level=false"
        elif cosy is not None:
            # Clean CosyVoice3 HiFT 24k->44.1k broadcast chain: linear -13 LUFS + silky natural Taiwanese vocal presence (zero sibilant harshness!)
            af_filter = "highpass=f=75,equalizer=f=220:t=q:w=1.2:g=0.8,equalizer=f=2800:t=q:w=1.0:g=1.8,treble=g=2.2:f=3900,alimiter=limit=0.891:level=false"
        else:
            # Legacy F5-TTS + Demucs vocal presence EQ (~1605Hz centroid)
            af_filter = "highpass=f=75,equalizer=f=220:t=q:w=1.2:g=1.1,treble=g=2.1:f=3800,loudnorm=I=-13.0:TP=-1.5:LRA=4.2"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(tmp_24k),
                "-af",
                af_filter,
                "-ar",
                "44100",
                "-ac",
                "2",
                str(final_wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_24k.unlink(missing_ok=True)

        seg_meta = {
            "id": seg_id,
            "engine": active_engine,
            "file": final_wav_path.name,
            "duration": total_dur,
            "voice_style": effective_role,
            "subtitles": subs,
        }
        meta_json_path.write_text(json.dumps(seg_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(seg_meta)
        if idx % 5 == 0 or idx == total:
            print(
                f"[TTS:{active_engine} {idx}/{total}] {seg_id} style={effective_role} dur={total_dur}s sents={len(sentences_zhtw)} cues={len(subs)}",
                flush=True,
            )

    res_out_file = Path(req.get("results_filename", "tts_results.json"))
    if not res_out_file.is_absolute():
        res_out_file = out_dir / res_out_file
    res_out_file.write_text(
        json.dumps(
            {
                "ok": True,
                "device": device,
                "engine": active_engine,
                "segments": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    del tts, cosy, breezy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def task_generate_images(req_path: Path, out_dir: Path) -> None:
    """Photorealistic RealVisXL V5.0 (28-step DPM++ 2M Karras) with SDXL Base 1.0 fallback."""
    import torch
    from diffusers import (
        AutoencoderKL,
        DPMSolverMultistepScheduler,
        EulerDiscreteScheduler,
        StableDiffusionXLPipeline,
    )

    req = json.loads(req_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for local SDXL image generation.")
    free_gib = torch.cuda.mem_get_info(0)[0] / (1024**3)
    if free_gib < 2.2:
        raise RuntimeError(f"Insufficient free CUDA VRAM ({free_gib:.2f} GiB < 2.2 GiB) for safe SDXL offload.")

    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    has_realvis = (hf_hub_cache / "models--SG161222--RealVisXL_V5.0").is_dir()
    has_fp16_vae = (hf_hub_cache / "models--madebyollin--sdxl-vae-fp16-fix").is_dir()

    vae = None
    if has_fp16_vae:
        try:
            vae = AutoencoderKL.from_pretrained(
                "madebyollin/sdxl-vae-fp16-fix",
                torch_dtype=torch.float16,
                local_files_only=True,
            )
        except Exception:
            vae = None

    use_realvis = False
    pipe = None
    if has_realvis:
        try:
            pipe_kwargs = {"torch_dtype": torch.float16, "local_files_only": True}
            if vae is not None:
                pipe_kwargs["vae"] = vae
            pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", **pipe_kwargs)
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="dpmsolver++",
            )
            use_realvis = True
        except Exception as exc:
            print(f"[WARN] RealVisXL_V5.0 load fallback ({exc}); using SDXL Base 1.0.", flush=True)
            pipe = None

    if pipe is None:
        base_kwargs = {"torch_dtype": torch.float16, "variant": "fp16"}
        if vae is not None:
            base_kwargs["vae"] = vae
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0", **base_kwargs
        )
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    if free_gib >= 9.0:
        pipe = pipe.to("cuda")
    elif free_gib >= 5.0:
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    steps = 28 if use_realvis else 24
    cfg_scale = 5.5 if use_realvis else 6.5
    engine_tag = "REALVISXL-V5" if use_realvis else "SDXL-24STEP"

    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    total = len(req["images"])
    for idx, item in enumerate(req["images"], 1):
        img_id = item["id"]
        prompt = item["prompt"]
        neg_prompt = item.get(
            "negative_prompt",
            (
                "text, letters, chinese characters, english words, typography, signage, labels, watermark, logo, "
                "gibberish writing, portrait face looking at camera, cartoon, anime, CGI, 3d render, illustration, "
                "oversaturated neon, dark gloomy vignette, blurry, melted, deformed hands, lowres"
            ),
        )
        w = int(item.get("width", 1344))
        h = int(item.get("height", 768))
        seed = int(item.get("seed", 42))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        img = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=w,
            height=h,
            num_inference_steps=int(item.get("steps", steps)),
            guidance_scale=float(item.get("cfg_scale", cfg_scale)),
            generator=gen,
        ).images[0]
        out_file = out_dir / f"{img_id}.png"
        img.save(out_file)
        generated.append({"id": img_id, "file": out_file.name, "width": w, "height": h, "engine": engine_tag})
        if idx % 4 == 0 or idx == total:
            print(f"[{engine_tag} {idx}/{total}] {img_id} ({w}x{h}) saved", flush=True)

    (out_dir / "image_results.json").write_text(
        json.dumps({"ok": True, "engine": engine_tag, "images": generated}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["llm_generate", "synthesize_voice", "generate_images"])
    ap.add_argument("--req", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.task == "llm_generate":
        task_llm_generate(args.req, args.out)
    elif args.task == "synthesize_voice":
        task_synthesize_voice(args.req, args.out)
    elif args.task == "generate_images":
        task_generate_images(args.req, args.out)


if __name__ == "__main__":
    main()
