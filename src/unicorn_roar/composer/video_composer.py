"""V5 Reference-Aligned Broadcast Video Composer for 獨角獸那麼叫 (@unicorn-roar).

Aligned across 43 real `@unicorn-roar` reference videos (26 Long + 17 Short):
1. Silky Kinesthetic Shot Grouping (`體感` + `節奏`):
   - Groups short subtitle cues onto continuous 30fps visual shots (`2.0s - 4.0s` each) so live B-roll
     never micro-glitches mid-shot, while subtitles switch with millisecond precision on spoken syllables!
   - Caps static evidence/table/math holds at `~5.5s`, cutting naturally into topical 30fps live HD B-roll
     for follow-up commentary (`cuts/min ~ 19-23`, `median_shot ~ 2.5s`, `pct_shots_gt_8s < 4%`).
2. Authentic Audio Mastering (`聲音`):
   - `-13.0 LUFS` ITU-R BS.1770 studio voice + pure 16s non-melodramatic pizzicato pluck bed (`-31.5 dB`
     Long / `-25.0 dB` Short) + ZERO synthetic sine-wave click/pop noises + natural `0.22s-0.36s` inter-scene
     rhetorical breathing!
3. Pixel-Exact Subtitle Typography (`字幕`):
   - 16:9 Long: `56px` bold sans-serif in snug `rgba(28,28,28,198)` charcoal rectangle (`bottom_margin=46px`),
     and `46px` pure white text on `#000000` math boards (`kinetic_black`).
   - 9:16 Short: `58px` ultra-bold `#FFFFFF` text with `5px` `#000000` stroke (auto 1-2 balanced lines,
     zero boxy gray rectangle covering the Short stage!).
4. Authentic Short Stage (`1080x1920`):
   - `TOP_H=300` Heavy 900-weight 2-line hook + `STAGE_H=1280` crisp 5:6 stage + subtle `15px` `#828282`
     bottom disclaimer in clean black band.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from unicorn_roar.config import (
    ASSETS_DIR,
    get_corner_watermark_spec,
    get_voice_pack_dir,
    load_channel_profile,
)
from unicorn_roar.discovery.web_crawler import ResearchDossier, SourceCitation
from unicorn_roar.scriptwriter.generator import EpisodeBlueprint, SceneSpec
from unicorn_roar.visuals.chrome_cards import ChromeEvidenceRenderer
from unicorn_roar.visuals.image_gen import (
    load_cjk_font,
    load_latin_italic_font,
    render_kinetic_black_beats,
)
from unicorn_roar.visuals.video_broll import (
    fetch_episode_video_broll_pool,
    load_meme_clips,
    pick_broll_clip,
)


@lru_cache(maxsize=1)
def _nvenc_available() -> bool:
    if platform.system() != "Linux":
        return False
    if os.environ.get("UNICORN_USE_NVENC", "1").strip().lower() in ("0", "false", "no"):
        return False
    try:
        cp = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x180:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return cp.returncode == 0
    except Exception:
        return False


def _video_encoder_args() -> list[str]:
    if platform.system() == "Darwin":
        return ["-c:v", "h264_videotoolbox", "-b:v", "8200k", "-pix_fmt", "yuv420p"]
    if _nvenc_available():
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "20",
            "-b:v",
            "8200k",
            "-maxrate",
            "12000k",
            "-pix_fmt",
            "yuv420p",
        ]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"]


def _compose_max_workers() -> int:
    override = os.environ.get("UNICORN_COMPOSE_WORKERS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return int(override)
    # Keep concurrent NVENC sessions gentle on consumer RTX 5070 Ti shared with sibling jobs
    return 4 if _nvenc_available() else 6


_PROTECTED_WHITE_DATE_LAW_RE = re.compile(
    r"民國\s*\d{2,3}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?"
    r"|(?:19|20)\d{2}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?"
    r"|(?<!拖到)(?<!等到)(?:10\d|11\d)\s*年(?:\s*\d{1,2}\s*月)?前?"
    r"|\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?"
    r"|第\s*\d+(?:-\d+)?\s*[條項款號幕集]"
    r"|\d+\s*歲(?:以上|以下)?"
)

_KEY_NUMBER_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"\d[\d,]*\s*(?:萬|億|千|百)\s*\d[\d,]*\s*(?:千|百)?多?\s*(?:萬戶|億元|萬元|公升|毫升|公斤|公克|戶|元|人|件|倍|處|成|種|罐|瓶|家|款|[%％])?"
    r"|\d+(?:[.,~～\-/]\d+)*\s*(?:[%％℃°]|°C|萬戶|億元|萬元|千萬|百萬|千多戶|多戶|公升|毫升|公斤|公克|萬|億|千|百|戶|元|人|件|倍|成|處|大|年|天|小時|分鐘|秒|克|升|坪)?"
    r"|(?:零人|歸零)"
    r"|(?:百萬|千萬|幾千萬|幾千億|數千萬|數百億)(?:萬戶|億元|萬元|家庭|戶|元|人|件|倍)?"
    r"|(?:半|[一二兩三四五六七八九十]+)\s*(?:百|千|萬|億)+多?\s*(?:萬戶|億元|萬元|家庭|戶|元|人|件|倍)?"
    r"|[一二兩三四五六七八九十]+\s*(?:成|倍)"
    r")(?![A-Za-z])"
)

_RED_LEFT_TRIGGERS = (
    "砍到", "砍剩", "下修到", "下修至", "下修", "縮減約", "縮減", "縮水",
    "只剩", "僅剩", "也僅", "更只佔約", "只佔約", "只佔", "只有", "不到", "低於", "跌破",
    "暴增逾", "暴增", "飆破", "飆漲", "飆到", "漲到", "漲至", "漲價", "調漲", "多收", "加價", "貴",
    "不法獲利", "獲利", "撈走", "開罰", "重罰", "虧損", "短少", "蒸發",
    "拖到", "等到", "湊進", "湊約", "湊出", "擠出約", "擠出", "灑下", "混充", "只混", "逾",
)

_RED_RIGHT_TRIGGERS = (
    "還在決標", "居然還在決標", "未完工", "待開工", "補貼卻灑",
    "不法獲利", "暴利", "縮水", "租補湊進",
)


def segment_subtitle_color_spans(text: str) -> list[tuple[str, str]]:
    """Segment subtitle cue into `(substring, 'white' | 'yellow' | 'red')` spans for key numbers.

    - Calendar dates (`2026年8月`, `113年`), ages (`65歲`), and statutory article labels (`第19條`) stay `'white'`.
    - Key numbers (quantities, `%`, money, multiples, household counts, spoken scales like `百萬戶`/`五千戶`/`七成`)
      turn `'red'` on shock/cut/deficit/price-hike/surge triggers or `'yellow'` on baseline/benchmark metrics.
    """
    if not text:
        return []

    # Mask non-highlight calendar dates & law article numbers with same-length placeholders
    masked_chars = list(text)
    for m_prot in _PROTECTED_WHITE_DATE_LAW_RE.finditer(text):
        for k in range(m_prot.start(), m_prot.end()):
            masked_chars[k] = "口"
    masked = "".join(masked_chars)

    raw_matches = [m for m in _KEY_NUMBER_SPAN_RE.finditer(masked) if m.group(0).strip()]
    if not raw_matches:
        return [(text, "white")]

    has_contrast_pair = len(raw_matches) >= 2 and any(
        kw in text for kw in ("從", "砍", "下修", "飆", "混", "對比", "卻", "結果")
    )

    colored_ranges: list[tuple[int, int, str]] = []
    for idx_m, m in enumerate(raw_matches):
        s, e = m.start(), m.end()
        orig_tok = text[s:e]
        left_ctx = text[max(0, s - 6) : s]
        right_ctx = text[e : min(len(text), e + 7)]

        is_red = False
        if orig_tok in ("0人", "零人", "歸零", "0%", "0"):
            is_red = True
        elif any(trig in left_ctx for trig in _RED_LEFT_TRIGGERS):
            # Keep baseline `逾百萬戶` in `照顧逾百萬戶` yellow unless paired with `租補`/`暴增`
            if "逾" in left_ctx and not any(t in left_ctx for t in ("暴增逾", "砍", "只", "僅")) and "租補" not in right_ctx and "飆" not in left_ctx:
                is_red = False
            else:
                is_red = True
        elif any(right_ctx.startswith(trig) or trig in right_ctx[:5] for trig in _RED_RIGHT_TRIGGERS):
            is_red = True
        elif has_contrast_pair and idx_m >= 1:
            is_red = True

        colored_ranges.append((s, e, "red" if is_red else "yellow"))

    spans: list[tuple[str, str]] = []
    pos = 0
    for s, e, col in colored_ranges:
        if s > pos:
            spans.append((text[pos:s], "white"))
        spans.append((text[s:e], col))
        pos = e
    if pos < len(text):
        spans.append((text[pos:], "white"))
    return spans


_LONG_SUB_PALETTE: dict[str, tuple[int, int, int, int]] = {
    "white": (255, 255, 255, 255),
    "yellow": (255, 230, 0, 255),
    "red": (255, 74, 74, 255),
}

_SHORT_SUB_PALETTE: dict[str, tuple[int, int, int, int]] = {
    "white": (255, 255, 255, 255),
    "yellow": (255, 232, 0, 255),
    "red": (255, 48, 48, 255),
}


def _draw_snug_subtitle_pill(
    draw: ImageDraw.ImageDraw,
    text: str,
    canvas_w: int,
    bottom_y: int,
    font_size: int = 56,
    with_pill: bool = True,
) -> None:
    """Render pixel-exact @unicorn-roar 1080p subtitle with semantic Yellow/Red key-number highlighting."""
    if not text:
        return
    sz = font_size
    max_w = canvas_w - 72
    font = load_cjk_font(sz, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    while (bbox[2] - bbox[0]) > max_w and sz > 34:
        sz -= 2
        font = load_cjk_font(sz, bold=True)
        bbox = draw.textbbox((0, 0), text, font=font)

    spans = segment_subtitle_color_spans(text)
    total_adv = sum(float(draw.textlength(seg_t, font=font)) for seg_t, _ in spans)
    tw = max(bbox[2] - bbox[0], int(round(total_adv)))
    th = bbox[3] - bbox[1]
    x = max(28, (canvas_w - tw) // 2)
    y = bottom_y - th

    if with_pill:
        pad_x, pad_y = 14, 8
        draw.rectangle(
            [x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y + 2],
            fill=(22, 22, 22, 208),
        )

    cur_x = float(x)
    for seg_txt, col_key in spans:
        if not seg_txt:
            continue
        fill_rgba = _LONG_SUB_PALETTE.get(col_key, _LONG_SUB_PALETTE["white"])
        ix = int(round(cur_x))
        draw.text((ix, y - bbox[1]), seg_txt, font=font, fill=fill_rgba)
        if col_key != "white":
            # Subtle 1px horizontal embolden so yellow & red key numbers carry extra visual punch!
            draw.text((ix + 1, y - bbox[1]), seg_txt, font=font, fill=fill_rgba)
        cur_x += float(draw.textlength(seg_txt, font=font))


def _split_short_two_lines(text: str) -> list[str]:
    """Split Short subtitle into 1 or 2 balanced lines WITHOUT ever splitting inside a number/unit span!"""
    t = text.strip()
    if len(t) <= 12:
        return [t]
    if " " in t:
        parts = [p.strip() for p in t.split(" ", 1) if p.strip()]
        if len(parts) == 2:
            return parts

    protected_spans = [(m.start(), m.end()) for m in _KEY_NUMBER_SPAN_RE.finditer(t)]
    mid = len(t) // 2
    best_split = mid
    best_dist = 999
    for idx in range(3, len(t) - 2):
        if any(s < idx < e for s, e in protected_spans):
            continue
        dist = abs(idx - mid)
        if dist < best_dist:
            best_dist = dist
            best_split = idx
    return [t[:best_split], t[best_split:]]


def _draw_short_stroked_subtitle(
    draw: ImageDraw.ImageDraw,
    text: str,
    canvas_w: int,
    bottom_y: int,
    font_size: int = 58,
) -> None:
    """Render Short `#FFFFFF` + semantic `#FFE800`/`#FF3030` bold subtitle with heavy `#000000` stroke."""
    if not text:
        return
    t_clean = text.strip()
    full_spans = segment_subtitle_color_spans(t_clean)
    # Build per-character color array on `t_clean` so 2-line wrapping preserves full-sentence context!
    char_colors: list[str] = []
    for seg_t, col_k in full_spans:
        char_colors.extend([col_k] * len(seg_t))

    lines = _split_short_two_lines(t_clean)
    max_w = canvas_w - 64
    sz = font_size
    font = load_cjk_font(sz, bold=True)
    while sz > 40:
        if all((draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0]) <= max_w for ln in lines):
            break
        sz -= 2
        font = load_cjk_font(sz, bold=True)

    bbs = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
    hs = [bb[3] - bb[1] for bb in bbs]
    gap = 12
    total_h = sum(hs) + gap * (len(lines) - 1)
    cur_y = bottom_y - total_h

    # Map character colors onto each wrapped line (accounting for any stripped single space separator)
    search_pos = 0
    for ln, bb in zip(lines, bbs):
        idx_in_full = t_clean.find(ln, search_pos)
        if idx_in_full == -1:
            idx_in_full = search_pos
        ln_cols = char_colors[idx_in_full : idx_in_full + len(ln)]
        search_pos = idx_in_full + len(ln)

        # Group contiguous same-color runs in `ln`
        ln_spans: list[tuple[str, str]] = []
        for ch, ck in zip(ln, ln_cols):
            if ln_spans and ln_spans[-1][1] == ck:
                ln_spans[-1] = (ln_spans[-1][0] + ch, ck)
            else:
                ln_spans.append((ch, ck))

        total_adv = sum(float(draw.textlength(st, font=font)) for st, _ in ln_spans)
        cx = float(max(24, (canvas_w - int(round(total_adv))) // 2))
        for st, ck in ln_spans:
            fill_c = _SHORT_SUB_PALETTE.get(ck, _SHORT_SUB_PALETTE["white"])
            ix = int(round(cx))
            for dx_em in (0, 1):
                draw.text(
                    (ix + dx_em, cur_y - bb[1]),
                    st,
                    font=font,
                    fill=fill_c,
                    stroke_width=5,
                    stroke_fill=(0, 0, 0, 255),
                )
            cx += float(draw.textlength(st, font=font))
        cur_y += (bb[3] - bb[1]) + gap


def _render_short_header_banner(
    width: int,
    height: int,
    line1: str,
    line2: str,
    line2_color: str = "red",
) -> Image.Image:
    """Render @unicorn-roar 900-weight Heavy 2-line Short Hook (`1080x300`)."""
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    draw = ImageDraw.Draw(layer)

    c1 = (255, 232, 0, 255)
    c2_map = {
        "red": (255, 32, 32, 255),
        "yellow": (255, 232, 0, 255),
        "white": (255, 255, 255, 255),
    }
    c2 = c2_map.get(line2_color, (255, 32, 32, 255))

    usable_w = width - 44
    lines_spec = [(line1.strip(), c1), (line2.strip(), c2)]
    fonts = []
    heights = []
    for txt, _ in lines_spec:
        n_ch = max(5, len(txt))
        sz = min(104, max(54, int(usable_w / n_ch * 0.96)))
        f = load_cjk_font(sz, bold=True)
        bb = draw.textbbox((0, 0), txt or "獨角獸", font=f)
        while (bb[2] - bb[0]) > usable_w and sz > 44:
            sz -= 2
            f = load_cjk_font(sz, bold=True)
            bb = draw.textbbox((0, 0), txt or "獨角獸", font=f)
        fonts.append((f, sz, bb))
        heights.append(bb[3] - bb[1])

    gap = 18
    total_h = sum(heights) + gap
    cur_y = max(20, (height - total_h) // 2)

    for (txt, col), (f, _, bb) in zip(lines_spec, fonts):
        if not txt:
            continue
        tw = bb[2] - bb[0]
        cx = max(20, (width - tw) // 2)
        # Double-pass 1px embolden for true Heavy/Black 900-weight visual punch
        for dx_em in (0, 1):
            draw.text(
                (cx + dx_em, cur_y - bb[1]),
                txt,
                font=f,
                fill=col,
                stroke_width=5,
                stroke_fill=(0, 0, 0, 255),
            )
        cur_y += (bb[3] - bb[1]) + gap

    return layer


def _load_scaled_corner_watermark(
    wm_spec: dict[str, Any] | None,
    is_short: bool = False,
) -> tuple[Image.Image, int, int] | None:
    """Load & scale brand corner logo RGBA bug when enabled for secondary brands (`None` for Brand 1)."""
    if not wm_spec:
        return None
    img_path = Path(wm_spec["image_path"])
    if not img_path.exists():
        return None
    sz = int(wm_spec["short_size_px"] if is_short else wm_spec["long_size_px"])
    opacity = max(0.05, min(1.0, float(wm_spec.get("opacity", 0.82))))
    wm_im = Image.open(img_path).convert("RGBA").resize((sz, sz), Image.Resampling.LANCZOS)
    if opacity < 0.999:
        r, g, b, a = wm_im.split()
        a = a.point(lambda px: int(round(px * opacity)))
        wm_im = Image.merge("RGBA", (r, g, b, a))
    if is_short:
        wx = 1080 - int(wm_spec["short_margin_right"]) - sz
        wy = 300 + int(wm_spec["short_margin_top"])
    else:
        wx = 1920 - int(wm_spec["long_margin_right"]) - sz
        wy = int(wm_spec["long_margin_top"])
    return wm_im, wx, wy


def _stamp_corner_logo(
    canvas_rgba: Image.Image,
    corner_wm: tuple[Image.Image, int, int] | None,
) -> None:
    if corner_wm is None:
        return
    wm_im, wx, wy = corner_wm
    canvas_rgba.alpha_composite(wm_im, (wx, wy))


def _load_huh_meme_sfx(huh_wav_path: Path | None, sr: int = 44100) -> np.ndarray | None:
    """Load real `Huh?!` meme sound effect ONLY (ZERO synthetic sine-wave beep/click noises!)."""
    if huh_wav_path is None or not huh_wav_path.exists():
        return None
    try:
        data, fsr = sf.read(str(huh_wav_path), dtype="float32")
        if fsr != sr:
            return None
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)
        return (data * 0.58).astype(np.float32)
    except Exception:
        return None


def _build_clean_pluck_bgm_bed(
    total_samples: int,
    work_dir: Path,
    sr: int = 44100,
    gain_db: float = -31.5,
) -> np.ndarray:
    """Load pure 16s non-melodramatic pizzicato pluck loop (`clean_pluck_loop_bgm.wav`) at `-31.5 dB` Long / `-25.0 dB` Short."""
    pack_dir = get_voice_pack_dir()
    ref_pack_fallback = ASSETS_DIR / "voice_clone" / "reference_pack"
    clean_wav = pack_dir / "clean_pluck_loop_bgm.wav"
    if not clean_wav.exists() and (ref_pack_fallback / "clean_pluck_loop_bgm.wav").exists():
        clean_wav = ref_pack_fallback / "clean_pluck_loop_bgm.wav"
    fallback_mp3 = pack_dir / "investigative_pizzicato_bgm.mp3"
    if not fallback_mp3.exists() and (ref_pack_fallback / "investigative_pizzicato_bgm.mp3").exists():
        fallback_mp3 = ref_pack_fallback / "investigative_pizzicato_bgm.mp3"
    if total_samples <= 0:
        return np.zeros((1, 2), dtype=np.float32)

    work_dir.mkdir(parents=True, exist_ok=True)
    src_wav = clean_wav
    if not src_wav.exists():
        if not fallback_mp3.exists():
            return np.zeros((total_samples, 2), dtype=np.float32)
        src_wav = work_dir / "_bgm_pluck_only_44k.wav"
        if not src_wav.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(fallback_mp3),
                    "-af",
                    "atrim=0.45:16.45,asetpts=PTS-STARTPTS,highpass=f=85,equalizer=f=2400:t=q:w=1.1:g=-5.5,lowpass=f=5000",
                    "-ar",
                    str(sr),
                    "-ac",
                    "2",
                    str(src_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    bgm_raw, _ = sf.read(str(src_wav), dtype="float32")
    if bgm_raw.ndim == 1:
        bgm_raw = np.stack([bgm_raw, bgm_raw], axis=1)
    rms = float(np.sqrt(np.mean(bgm_raw**2)) + 1e-9)
    bgm_unit = bgm_raw * (0.16 / rms)

    xfade = min(int(0.65 * sr), len(bgm_unit) // 6)
    bed = bgm_unit
    while len(bed) < total_samples + sr:
        if xfade > 64:
            fo = np.linspace(1.0, 0.0, xfade, dtype=np.float32)[:, None]
            fi = np.linspace(0.0, 1.0, xfade, dtype=np.float32)[:, None]
            mid = bed[-xfade:] * fo + bgm_unit[:xfade] * fi
            bed = np.concatenate([bed[:-xfade], mid, bgm_unit[xfade:]], axis=0)
        else:
            bed = np.concatenate([bed, bgm_unit], axis=0)

    bed = bed[:total_samples].copy()
    fade_in = min(int(0.40 * sr), total_samples // 4)
    fade_out = min(int(1.20 * sr), total_samples // 4)
    if fade_in > 0:
        bed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out > 0:
        bed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    linear_gain = float(10.0 ** (gain_db / 20.0))
    return (bed * linear_gain).astype(np.float32)


def _mix_master_audio(
    scenes: list[SceneSpec],
    tts_map: dict[str, dict[str, Any]],
    out_mixed_wav: Path,
    huh_sfx_path: Path | None = None,
    inter_pause_sec: float = 0.22,
    bgm_gain_db: float = -31.5,
    is_short: bool = False,
) -> tuple[Path, list[tuple[float, float]]]:
    """Assemble `-13.0 LUFS` studio narration + subtle pluck BGM + authentic `Huh?!` SFX (zero fake clicks!)."""
    sr = 44100
    chunks: list[np.ndarray] = []
    timings: list[tuple[float, float]] = []
    huh_positions: list[int] = []

    cursor = 0.0
    for i, sc in enumerate(scenes):
        wav_path = Path(tts_map[sc.scene_id]["local_path"])
        data, file_sr = sf.read(str(wav_path), dtype="float32")
        if file_sr != sr:
            raise ValueError(f"Expected 44100Hz WAV, got {file_sr}")
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)

        start_t = cursor
        dur = len(data) / float(sr)
        end_t = start_t + dur
        timings.append((start_t, end_t))
        chunks.append(data)

        subs = tts_map[sc.scene_id].get("subtitles", [])
        # Trigger `Huh?!` audio ONLY on opening hook meme (`i == 0`) so it lands cleanly like `-fWWNfBPbMM`!
        if i == 0 and sc.trigger_meme and len(subs) >= 2:
            meme_t = start_t + float(subs[1]["start"])
            huh_positions.append(int(meme_t * sr))

        cursor = end_t
        if i < len(scenes) - 1:
            # Slightly longer breath at Act transitions (every ~9 scenes in Long) for natural narrative cadence
            pause_s = (inter_pause_sec + 0.14) if (not is_short and (i + 1) % 9 == 0) else inter_pause_sec
            chunks.append(np.zeros((int(pause_s * sr), 2), dtype=np.float32))
            cursor += pause_s

    chunks.append(np.zeros((int(0.32 * sr), 2), dtype=np.float32))
    voice_track = np.concatenate(chunks, axis=0)
    total_samples = len(voice_track)

    sfx_layer = np.zeros_like(voice_track)
    huh_arr = _load_huh_meme_sfx(huh_sfx_path, sr=sr)
    if huh_arr is not None:
        for sample_pos in huh_positions:
            end_pos = min(total_samples, sample_pos + len(huh_arr))
            if end_pos > sample_pos:
                sfx_layer[sample_pos:end_pos] += huh_arr[: end_pos - sample_pos]

    bgm_bed = _build_clean_pluck_bgm_bed(total_samples, out_mixed_wav.parent, sr=sr, gain_db=bgm_gain_db)
    mixed = np.clip(voice_track + sfx_layer + bgm_bed, -0.97, 0.97)
    raw_mix_wav = out_mixed_wav.parent / f"_raw_{out_mixed_wav.name}"
    out_mixed_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(raw_mix_wav), mixed, sr, subtype="PCM_16")

    # Final ITU-R BS.1770 broadcast loudness lock (-13.05 LUFS matching 26-video median!)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mix_wav),
            "-af",
            "loudnorm=I=-13.1:TP=-1.2:LRA=3.8",
            "-ar",
            str(sr),
            "-ac",
            "2",
            str(out_mixed_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mix_wav.unlink(missing_ok=True)
    return out_mixed_wav, timings


def _prerender_all_scene_assets(
    scenes: list[SceneSpec],
    citations_by_id: dict[str, SourceCitation],
    default_cite: SourceCitation | None,
    ai_images: dict[str, Path],
    stage_w: int,
    stage_h: int,
    work_dir: Path,
    tag: str,
) -> tuple[dict[str, list[Path]], dict[str, Path]]:
    """Pre-render Chrome evidence beats, regulatory tables, `#000000` math boards & scrolling comment sheets."""
    beats_by_scene: dict[str, list[Path]] = {}
    comment_sheets: dict[str, Path] = {}
    beats_dir = work_dir / f"{tag}_beats"
    beats_dir.mkdir(parents=True, exist_ok=True)

    any_ai_imgs = list(ai_images.values())
    used_card_thumbs: set[Path] = set()

    with ChromeEvidenceRenderer() as chrome_renderer:
        for sc in scenes:
            cite = citations_by_id.get(sc.citation_id or "", default_cite)
            prefix = beats_dir / sc.scene_id
            cand_img = ai_images.get(sc.scene_id)
            if cand_img is None and any_ai_imgs:
                for p_try in any_ai_imgs:
                    if p_try not in used_card_thumbs:
                        cand_img = p_try
                        break
            hero_img = cand_img if (cand_img is not None and cand_img not in used_card_thumbs) else None

            if sc.scene_mode in ("news_portal", "official_gov_doc", "gov_web_portal"):
                if hero_img is not None:
                    used_card_thumbs.add(hero_img)
                heading = sc.document_heading or (cite.title if cite else sc.narration[:28])
                paras = sc.document_paragraphs or (cite.paragraphs if cite else [heading])
                beats_by_scene[sc.scene_id] = chrome_renderer.render_two_beat_evidence(
                    template_kind=sc.scene_mode,
                    heading=heading,
                    paragraphs=paras,
                    quote=sc.red_underline_quote,
                    citation=cite,
                    width=stage_w,
                    height=stage_h,
                    out_prefix=prefix,
                    include_watermark=True,
                    hero_image_path=hero_img,
                )
            elif sc.scene_mode == "product_comparison" and sc.comparison is not None:
                cmp = sc.comparison
                beats_by_scene[sc.scene_id] = chrome_renderer.render_comparison_beats(
                    heading=cmp.heading,
                    left_title=cmp.left_title,
                    left_points=cmp.left_points,
                    right_title=cmp.right_title,
                    right_points=cmp.right_points,
                    delta_badge=cmp.delta_badge,
                    citation=cite,
                    width=stage_w,
                    height=stage_h,
                    out_prefix=prefix,
                )
            elif sc.scene_mode == "netizen_comments":
                cmts = [c.model_dump() for c in sc.comments]
                sheet_p = chrome_renderer.render_scrolling_comment_sheet(
                    comments=cmts,
                    width=stage_w,
                    stage_height=stage_h,
                    out_path=beats_dir / f"{sc.scene_id}_yt_sheet.png",
                )
                comment_sheets[sc.scene_id] = sheet_p
                beats_by_scene[sc.scene_id] = [sheet_p]
            elif sc.scene_mode == "kinetic_black":
                beats_by_scene[sc.scene_id] = render_kinetic_black_beats(
                    sc, stage_w, stage_h, prefix
                )
            else:
                img_p = ai_images.get(sc.scene_id) or (any_ai_imgs[0] if any_ai_imgs else None)
                beats_by_scene[sc.scene_id] = [img_p] if img_p else []

    return beats_by_scene, comment_sheets


def _group_subs_into_visual_blocks(
    subs: list[dict[str, Any]],
    target_block_dur: float = 2.85,
    max_block_dur: float = 4.30,
    reserve_second_cue_for_meme: bool = False,
) -> list[list[dict[str, Any]]]:
    """Group consecutive subtitle cues into `2.0s - 4.2s` visual shot blocks.

    Prevents `<1.0s` jarring jump-cuts on short phrases while ensuring continuous 30fps playback
    under millisecond-accurate subtitle transitions!
    """
    if not subs:
        return []
    blocks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_dur = 0.0

    for idx, s in enumerate(subs):
        d = max(0.12, float(s["end"]) - float(s["start"]))
        # Keep cue 0 separate when cue 1 triggers an opening reaction meme (`Huh?` cat!)
        if reserve_second_cue_for_meme and idx == 1 and cur:
            blocks.append(cur)
            cur = [s]
            cur_dur = d
            if d >= 1.25:
                blocks.append(cur)
                cur = []
                cur_dur = 0.0
            continue
        if reserve_second_cue_for_meme and len(blocks) == 1 and cur and (cur_dur + d) >= 1.35:
            cur.append(s)
            blocks.append(cur)
            cur = []
            cur_dur = 0.0
            continue

        if cur and (cur_dur >= target_block_dur or (cur_dur + d) > max_block_dur):
            blocks.append(cur)
            cur = [s]
            cur_dur = d
        else:
            cur.append(s)
            cur_dur += d

    if cur:
        # Merge trailing tiny `<1.1s` orphan onto previous block if combined <= 5.0s
        if blocks and cur_dur < 1.15:
            prev_dur = sum(max(0.12, float(x["end"]) - float(x["start"])) for x in blocks[-1])
            if prev_dur + cur_dur <= 5.10 and not (reserve_second_cue_for_meme and len(blocks) == 2):
                blocks[-1].extend(cur)
                return blocks
        blocks.append(cur)
    return blocks


def _encode_continuous_video_block_with_sub_cues(
    src_mp4: Path,
    cue_overlays: list[tuple[Path, float]],
    out_mp4: Path,
    canvas_w: int,
    canvas_h: int,
    stage_y: int = 0,
    stage_h: int | None = None,
    ss_offset: float = 0.0,
    fps: int = 30,
) -> None:
    """Play ONE continuous 30fps live video shot smoothly across 1..N timed subtitle overlays (ZERO mid-shot jump!)."""
    st_h = stage_h or canvas_h
    total_dur = round(sum(d for _, d in cue_overlays), 3)

    cmd = [
        "ffmpeg",
        "-y",
        "-stream_loop",
        "-1",
        "-ss",
        f"{ss_offset:.2f}",
        "-t",
        f"{total_dur:.3f}",
        "-i",
        str(src_mp4),
    ]
    for ov_png, _ in cue_overlays:
        cmd += ["-loop", "1", "-t", f"{total_dur:.3f}", "-i", str(ov_png)]

    if stage_y == 0 and st_h == canvas_h:
        fc_parts = [
            f"[0:v]scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase,"
            f"crop={canvas_w}:{canvas_h},fps={fps},setsar=1[v0]"
        ]
    else:
        fc_parts = [
            f"[0:v]scale={canvas_w}:{st_h}:force_original_aspect_ratio=increase,"
            f"crop={canvas_w}:{st_h},fps={fps},"
            f"pad={canvas_w}:{canvas_h}:0:{stage_y}:black,setsar=1[v0]"
        ]

    t_cur = 0.0
    for k, (_, c_dur) in enumerate(cue_overlays):
        t_end = round(t_cur + c_dur, 3)
        if k == len(cue_overlays) - 1:
            en_expr = f"gte(t,{t_cur:.3f})"
        else:
            en_expr = f"gte(t,{t_cur:.3f})*lt(t,{t_end:.3f})"
        fc_parts.append(f"[v{k}][{k + 1}:v]overlay=0:0:format=auto:enable='{en_expr}'[v{k + 1}]")
        t_cur = t_end

    cmd += [
        "-filter_complex",
        ";".join(fc_parts),
        "-map",
        f"[v{len(cue_overlays)}]",
        "-an",
        "-t",
        f"{total_dur:.3f}",
        "-r",
        str(fps),
        *_video_encoder_args(),
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _encode_scrolling_sheet_with_overlay(
    sheet_png: Path,
    overlay_rgba_png: Path,
    out_mp4: Path,
    dur: float,
    y_start: float,
    scroll_px_per_sec: float,
    canvas_w: int,
    canvas_h: int,
    stage_y: int = 0,
    stage_h: int | None = None,
    fps: int = 30,
) -> None:
    """Smooth 30fps upward vertical scroll over a full-bleed YouTube Taiwan comment thread."""
    st_h = stage_h or canvas_h
    crop_expr = f"crop=w={canvas_w}:h={st_h}:x=0:y='min(ih-{st_h},{y_start:.1f}+t*{scroll_px_per_sec:.1f})'"
    if stage_y == 0 and st_h == canvas_h:
        fc = f"[0:v]{crop_expr},fps={fps},setsar=1[bg];[bg][1:v]overlay=0:0:format=auto[v]"
    else:
        fc = (
            f"[0:v]{crop_expr},fps={fps},"
            f"pad={canvas_w}:{canvas_h}:0:{stage_y}:black,setsar=1[bg];"
            f"[bg][1:v]overlay=0:0:format=auto[v]"
        )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(sheet_png),
            "-loop",
            "1",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(overlay_rgba_png),
            "-filter_complex",
            fc,
            "-map",
            "[v]",
            "-an",
            "-t",
            f"{dur:.3f}",
            "-r",
            str(fps),
            *_video_encoder_args(),
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _allocate_episode_broll_plan(
    scenes: list[SceneSpec],
    broll_pool: list[Path],
) -> dict[str, list[tuple[Path, float]]]:
    """Deterministic without-replacement B-roll deck across ALL scenes (including commentary tail of evidence scenes!)."""
    if not broll_pool:
        return {}
    deck = list(broll_pool)
    plan: dict[str, list[tuple[Path, float]]] = {}
    cursor = 0
    pass_num = 0
    opening_clip = deck[0]

    for idx, sc in enumerate(scenes):
        slots: list[tuple[Path, float]] = []
        if idx == max(0, len(scenes) - 3):
            slots.append((opening_clip, 2.2))
        n_needed = 5 if sc.scene_mode == "ai_scene" else 3
        while len(slots) < n_needed:
            if cursor >= len(deck):
                cursor = 0
                pass_num += 1
            clip = deck[cursor]
            cursor += 1
            ss_off = round((pass_num * 1.1 + (cursor % 3) * 0.5) % 2.2, 2)
            slots.append((clip, ss_off))
        plan[sc.scene_id] = slots
    return plan


def _render_static_beat_cues(
    beat_rgba: Image.Image,
    block_cues: list[dict[str, Any]],
    scene_dir: Path,
    block_idx: int,
    canvas_w: int,
    canvas_h: int,
    is_black_board: bool = False,
    fps: int = 30,
    corner_wm: tuple[Image.Image, int, int] | None = None,
) -> list[str]:
    """Render crisp static beat across cue sub-slices with zero-flicker subtitle transitions."""
    out_names: list[str] = []
    for sub_k, sub in enumerate(block_cues):
        dur = max(0.12, round(float(sub["end"]) - float(sub["start"]), 3))
        frame = beat_rgba.copy()
        _stamp_corner_logo(frame, corner_wm)
        _draw_snug_subtitle_pill(
            ImageDraw.Draw(frame),
            sub["text"],
            canvas_w=canvas_w,
            bottom_y=canvas_h - 46,
            font_size=46 if is_black_board else 56,
            with_pill=not is_black_board,
        )
        png_p = scene_dir / f"blk_{block_idx:02d}_{sub_k:02d}.png"
        mp4_p = scene_dir / f"blk_{block_idx:02d}_{sub_k:02d}.mp4"
        frame.convert("RGB").save(png_p)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(png_p),
                "-t",
                f"{dur:.3f}",
                "-r",
                str(fps),
                *_video_encoder_args(),
                str(mp4_p),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        out_names.append(mp4_p.name)
    return out_names


def _render_long_scene_clip(
    idx: int,
    scene: SceneSpec,
    beats: list[Path],
    comment_sheet: Path | None,
    broll_pool: list[Path],
    meme_clips: list[Path],
    tts_info: dict[str, Any],
    scene_total_dur: float,
    work_dir: Path,
    scene_broll_slots: list[tuple[Path, float]] | None = None,
    unique_ai_photo: Path | None = None,
    corner_wm: tuple[Image.Image, int, int] | None = None,
) -> Path:
    W, H, FPS = 1920, 1080, 30
    scene_dir = work_dir / f"long_{scene.scene_id}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = work_dir / f"seg_{idx:03d}_{scene.scene_id}.mp4"

    subs = [dict(s) for s in tts_info["subtitles"]]
    if subs:
        subs[-1]["end"] = round(scene_total_dur, 3)
    else:
        subs = [{"start": 0.0, "end": round(scene_total_dur, 3), "text": scene.narration[:16]}]

    loaded_beats = {p: Image.open(p).convert("RGBA") for p in set(beats) if p and p.exists()}
    concat_lines: list[str] = []
    scroll_y = 0.0
    broll_cursor = 0

    def _next_broll() -> tuple[Path, float]:
        nonlocal broll_cursor
        if scene_broll_slots:
            slot = scene_broll_slots[broll_cursor % len(scene_broll_slots)]
            broll_cursor += 1
            return slot
        clip = pick_broll_clip(broll_pool, f"{scene.scene_id}_b{broll_cursor}")
        broll_cursor += 1
        assert clip is not None
        return clip, 0.6

    # CASE A: Smooth 30fps scrolling YouTube Taiwan comment wall (capped at ~6.8s, then cuts to live B-roll!)
    if scene.scene_mode == "netizen_comments" and comment_sheet is not None:
        cum_t = 0.0
        tail_cues: list[dict[str, Any]] = []
        for s_i, sub in enumerate(subs):
            dur = max(0.12, round(float(sub["end"]) - float(sub["start"]), 3))
            if cum_t >= 6.8 and broll_pool:
                tail_cues.append(sub)
                continue
            ov_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            _stamp_corner_logo(ov_img, corner_wm)
            _draw_snug_subtitle_pill(ImageDraw.Draw(ov_img), sub["text"], canvas_w=W, bottom_y=H - 46, font_size=56, with_pill=True)
            ov_path = scene_dir / f"ov_c{s_i:02d}.png"
            sub_mp4 = scene_dir / f"cue_c{s_i:02d}.mp4"
            ov_img.save(ov_path)
            _encode_scrolling_sheet_with_overlay(comment_sheet, ov_path, sub_mp4, dur, scroll_y, 92.0, W, H, fps=FPS)
            scroll_y += dur * 92.0
            cum_t += dur
            concat_lines.append(f"file '{sub_mp4.name}'")
        if tail_cues and broll_pool:
            for t_blk_i, blk in enumerate(_group_subs_into_visual_blocks(tail_cues)):
                clip_p, ss_o = _next_broll()
                ovs = []
                for c_k, c_sub in enumerate(blk):
                    cd = max(0.12, round(float(c_sub["end"]) - float(c_sub["start"]), 3))
                    oi = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    _stamp_corner_logo(oi, corner_wm)
                    _draw_snug_subtitle_pill(ImageDraw.Draw(oi), c_sub["text"], canvas_w=W, bottom_y=H - 46, font_size=56, with_pill=True)
                    op = scene_dir / f"tail_ov_{t_blk_i}_{c_k}.png"
                    oi.save(op)
                    ovs.append((op, cd))
                bmp4 = scene_dir / f"tail_broll_{t_blk_i}.mp4"
                _encode_continuous_video_block_with_sub_cues(clip_p, ovs, bmp4, W, H, ss_offset=ss_o, fps=FPS)
                concat_lines.append(f"file '{bmp4.name}'")
    else:
        # Group cues into silky `2.0s - 4.2s` visual shot blocks!
        want_meme = bool(scene.trigger_meme and meme_clips and len(subs) >= 2)
        blocks = _group_subs_into_visual_blocks(
            subs,
            target_block_dur=2.65 if scene.scene_mode == "ai_scene" else 2.50,
            max_block_dur=4.20,
            reserve_second_cue_for_meme=want_meme,
        )

        evidence_elapsed = 0.0
        for b_i, blk in enumerate(blocks):
            blk_dur = sum(max(0.12, float(x["end"]) - float(x["start"])) for x in blk)

            # 1. Selective Reaction Meme Cutaway (`1.3s - 2.2s` clean hold on block 1!)
            if want_meme and b_i == 1:
                # Opening hook uses `huh_white_cat.mp4` (index 1 in meme_manifest); later memes rotate distinct clips!
                m_clip = meme_clips[1 % len(meme_clips)] if idx == 0 else meme_clips[(idx + 2) % len(meme_clips)]
                ovs = []
                for c_k, c_sub in enumerate(blk):
                    cd = max(0.12, round(float(c_sub["end"]) - float(c_sub["start"]), 3))
                    oi = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    _stamp_corner_logo(oi, corner_wm)
                    _draw_snug_subtitle_pill(ImageDraw.Draw(oi), c_sub["text"], canvas_w=W, bottom_y=H - 46, font_size=56, with_pill=True)
                    op = scene_dir / f"meme_ov_{b_i}_{c_k}.png"
                    oi.save(op)
                    ovs.append((op, cd))
                m_mp4 = scene_dir / f"blk_meme_{b_i:02d}.mp4"
                _encode_continuous_video_block_with_sub_cues(m_clip, ovs, m_mp4, W, H, ss_offset=0.0, fps=FPS)
                concat_lines.append(f"file '{m_mp4.name}'")
                continue

            # 2. Pure Live-Action HD B-Roll Scene (`ai_scene`) OR Post-Evidence Commentary Handoff (`>5.6s`)
            max_card_hold = 7.2 if scene.scene_mode == "kinetic_black" else 5.6
            handoff_to_broll = bool(
                broll_pool
                and scene.scene_mode != "ai_scene"
                and b_i >= 2
                and evidence_elapsed >= max_card_hold
            )
            if (scene.scene_mode == "ai_scene" and broll_pool) or handoff_to_broll:
                clip_p, ss_o = _next_broll()
                ovs = []
                for c_k, c_sub in enumerate(blk):
                    cd = max(0.12, round(float(c_sub["end"]) - float(c_sub["start"]), 3))
                    oi = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                    _stamp_corner_logo(oi, corner_wm)
                    _draw_snug_subtitle_pill(ImageDraw.Draw(oi), c_sub["text"], canvas_w=W, bottom_y=H - 46, font_size=56, with_pill=True)
                    op = scene_dir / f"broll_ov_{b_i:02d}_{c_k:02d}.png"
                    oi.save(op)
                    ovs.append((op, cd))
                bmp4 = scene_dir / f"blk_broll_{b_i:02d}.mp4"
                _encode_continuous_video_block_with_sub_cues(clip_p, ovs, bmp4, W, H, ss_offset=ss_o, fps=FPS)
                concat_lines.append(f"file '{bmp4.name}'")
                continue

            # 3. Evidence Webpage / Statutory Zoom / Regulatory Table / `#000000` Incremental Math Board
            if scene.scene_mode in ("news_portal", "official_gov_doc", "gov_web_portal"):
                if b_i == 0:
                    # Split >2.2s first block or progress Overview -> 45% Redline -> 100% Tight Redline
                    beat_idx = 0
                elif b_i == 1 and len(beats) >= 3 and len(blocks) >= 3 and evidence_elapsed < 3.2:
                    beat_idx = 1
                else:
                    beat_idx = len(beats) - 1
            else:
                beat_idx = min(len(beats) - 1, b_i)

            # If a single evidence block is >= 3.2s on beat 0, show Overview on cue 0 and Tight Redline on cue 1+!
            if (
                scene.scene_mode in ("news_portal", "official_gov_doc", "gov_web_portal", "product_comparison")
                and b_i == 0
                and len(blk) >= 2
                and len(beats) >= 2
                and len(blocks) == 1
            ):
                first_names = _render_static_beat_cues(
                    loaded_beats[beats[0]], blk[:1], scene_dir, b_i * 10, W, H, is_black_board=False, fps=FPS, corner_wm=corner_wm
                )
                rest_names = _render_static_beat_cues(
                    loaded_beats[beats[-1]], blk[1:], scene_dir, b_i * 10 + 1, W, H, is_black_board=False, fps=FPS, corner_wm=corner_wm
                )
                concat_lines.extend(f"file '{nm}'" for nm in (first_names + rest_names))
            else:
                beat_p = beats[beat_idx]
                names = _render_static_beat_cues(
                    loaded_beats[beat_p],
                    blk,
                    scene_dir,
                    b_i,
                    W,
                    H,
                    is_black_board=(scene.scene_mode == "kinetic_black"),
                    fps=FPS,
                    corner_wm=corner_wm,
                )
                concat_lines.extend(f"file '{nm}'" for nm in names)
            evidence_elapsed += blk_dur

    list_txt = scene_dir / "concat.txt"
    list_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(out_mp4)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_mp4


def _render_short_scene_clip(
    idx: int,
    scene: SceneSpec,
    beats: list[Path],
    comment_sheet: Path | None,
    broll_pool: list[Path],
    meme_clips: list[Path],
    header_img: Image.Image,
    tts_info: dict[str, Any],
    scene_total_dur: float,
    work_dir: Path,
    disclaimer_lines: list[str],
    corner_wm: tuple[Image.Image, int, int] | None = None,
) -> Path:
    W, H, FPS = 1080, 1920, 30
    TOP_H = 300
    STAGE_H = 1280  # Crisp 5:6 stage (y=300..1580) matching 17 real @unicorn-roar Shorts!
    scene_dir = work_dir / f"short_{scene.scene_id}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = work_dir / f"short_seg_{idx:03d}_{scene.scene_id}.mp4"

    subs = [dict(s) for s in tts_info["subtitles"]]
    if subs:
        subs[-1]["end"] = round(scene_total_dur, 3)
    else:
        subs = [{"start": 0.0, "end": round(scene_total_dur, 3), "text": scene.narration[:13]}]

    disc_font = load_latin_italic_font(15)
    loaded_beats = {p: Image.open(p).convert("RGBA") for p in set(beats) if p and p.exists()}
    concat_lines: list[str] = []
    scroll_y = 0.0
    broll_idx = 0

    def _make_short_chrome_overlay(sub_txt: str, out_png: Path) -> Path:
        ov_frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ov_frame.alpha_composite(header_img, (0, 0))
        _stamp_corner_logo(ov_frame, corner_wm)
        ov_draw = ImageDraw.Draw(ov_frame)
        _draw_short_stroked_subtitle(
            ov_draw,
            sub_txt,
            canvas_w=W,
            bottom_y=TOP_H + STAGE_H - 34,
            font_size=58,
        )
        dy = TOP_H + STAGE_H + 125
        for dline in disclaimer_lines[:4]:
            ov_draw.text((22, dy), dline, font=disc_font, fill=(130, 130, 130, 255))
            dy += 21
        ov_frame.save(out_png)
        return out_png

    if scene.scene_mode == "netizen_comments" and comment_sheet is not None:
        for s_i, sub in enumerate(subs):
            dur = max(0.12, round(float(sub["end"]) - float(sub["start"]), 3))
            ov_p = _make_short_chrome_overlay(sub["text"], scene_dir / f"sov_c{s_i:02d}.png")
            smp4 = scene_dir / f"scue_c{s_i:02d}.mp4"
            _encode_scrolling_sheet_with_overlay(
                comment_sheet, ov_p, smp4, dur, scroll_y, 88.0, W, H, stage_y=TOP_H, stage_h=STAGE_H, fps=FPS
            )
            scroll_y += dur * 88.0
            concat_lines.append(f"file '{smp4.name}'")
    else:
        want_meme = bool(scene.trigger_meme and meme_clips and len(subs) >= 2)
        blocks = _group_subs_into_visual_blocks(
            subs,
            target_block_dur=2.25,
            max_block_dur=3.60,
            reserve_second_cue_for_meme=want_meme,
        )
        card_elapsed = 0.0
        prev_broll: Path | None = None

        for b_i, blk in enumerate(blocks):
            blk_dur = sum(max(0.12, float(x["end"]) - float(x["start"])) for x in blk)

            if want_meme and b_i == 1:
                m_clip = meme_clips[1 % len(meme_clips)] if idx == 0 else meme_clips[(idx + 2) % len(meme_clips)]
                ovs = [
                    (
                        _make_short_chrome_overlay(c["text"], scene_dir / f"smeme_{b_i}_{ck}.png"),
                        max(0.12, round(float(c["end"]) - float(c["start"]), 3)),
                    )
                    for ck, c in enumerate(blk)
                ]
                mmp4 = scene_dir / f"sblk_meme_{b_i:02d}.mp4"
                _encode_continuous_video_block_with_sub_cues(
                    m_clip, ovs, mmp4, W, H, stage_y=TOP_H, stage_h=STAGE_H, ss_offset=0.0, fps=FPS
                )
                concat_lines.append(f"file '{mmp4.name}'")
                continue

            handoff_broll = bool(broll_pool and scene.scene_mode != "ai_scene" and b_i >= 2 and card_elapsed >= 4.8)
            if (scene.scene_mode == "ai_scene" and broll_pool) or handoff_broll:
                prev_broll = pick_broll_clip(
                    broll_pool, f"short_{scene.scene_id}_b{broll_idx}", avoid_prev=prev_broll
                )
                broll_idx += 1
                assert prev_broll is not None
                ovs = [
                    (
                        _make_short_chrome_overlay(c["text"], scene_dir / f"sbroll_{b_i}_{ck}.png"),
                        max(0.12, round(float(c["end"]) - float(c["start"]), 3)),
                    )
                    for ck, c in enumerate(blk)
                ]
                bmp4 = scene_dir / f"sblk_broll_{b_i:02d}.mp4"
                _encode_continuous_video_block_with_sub_cues(
                    prev_broll, ovs, bmp4, W, H, stage_y=TOP_H, stage_h=STAGE_H, ss_offset=round((broll_idx * 1.1) % 4.5, 2), fps=FPS
                )
                concat_lines.append(f"file '{bmp4.name}'")
                continue

            beat_idx = min(len(beats) - 1, b_i if b_i < len(beats) else len(beats) - 1)
            beat_rgba = loaded_beats[beats[beat_idx]]
            for ck, c in enumerate(blk):
                dur = max(0.12, round(float(c["end"]) - float(c["start"]), 3))
                full_frame = Image.new("RGBA", (W, H), (0, 0, 0, 255))
                full_frame.alpha_composite(beat_rgba, (0, TOP_H))
                ov_p = _make_short_chrome_overlay(c["text"], scene_dir / f"scard_ov_{b_i}_{ck}.png")
                full_frame.alpha_composite(Image.open(ov_p).convert("RGBA"), (0, 0))
                fp = scene_dir / f"scard_{b_i:02d}_{ck:02d}.png"
                smp4 = scene_dir / f"scard_{b_i:02d}_{ck:02d}.mp4"
                full_frame.convert("RGB").save(fp)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-loop",
                        "1",
                        "-i",
                        str(fp),
                        "-t",
                        f"{dur:.3f}",
                        "-r",
                        str(FPS),
                        *_video_encoder_args(),
                        str(smp4),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                concat_lines.append(f"file '{smp4.name}'")
            card_elapsed += blk_dur

    list_txt = scene_dir / "concat.txt"
    list_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(out_mp4)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_mp4


def _export_srt(
    scenes: list[SceneSpec],
    tts_map: dict[str, dict[str, Any]],
    scene_timings: list[tuple[float, float]],
    srt_path: Path,
) -> Path:
    def _fmt_ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, rem = divmod(ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = []
    counter = 1
    for sc, (s_offset, _) in zip(scenes, scene_timings):
        for sub in tts_map[sc.scene_id]["subtitles"]:
            st = s_offset + float(sub["start"])
            et = s_offset + float(sub["end"])
            blocks.append(f"{counter}\n{_fmt_ts(st)} --> {_fmt_ts(et)}\n{sub['text']}\n")
            counter += 1
    srt_path.write_text("\n".join(blocks), encoding="utf-8")
    return srt_path


def compose_long_and_short_videos(
    blueprint: EpisodeBlueprint,
    dossier: ResearchDossier,
    tts_map: dict[str, dict[str, Any]],
    ai_images: dict[str, Path],
    run_dir: Path,
) -> dict[str, Any]:
    """Compose V5 reference-aligned 16:9 Long Episode + 9:16 Traffic-Push Short."""
    profile = load_channel_profile()
    wm_spec = get_corner_watermark_spec()
    long_corner_wm = _load_scaled_corner_watermark(wm_spec, is_short=False)
    short_corner_wm = _load_scaled_corner_watermark(wm_spec, is_short=True)
    disclaimer_en = profile["visual_specs"]["short_video"]["footer_disclaimer_en"]
    citations_by_id = {c.source_id: c for c in dossier.citations}
    default_cite = dossier.citations[0] if dossier.citations else None

    work_dir = run_dir / "temp" / "compose"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_kws = [
        sc.wikimedia_query
        for sc in blueprint.long_video.scenes
        if sc.wikimedia_query and len(sc.wikimedia_query) >= 3
    ]
    broll_pool = fetch_episode_video_broll_pool(blueprint.pillar, extra_keywords=extra_kws, target_count=75)
    meme_clips, huh_sfx = load_meme_clips()

    # === 1. COMPOSE 16:9 LONG VIDEO ===
    long_scenes = blueprint.long_video.scenes
    long_broll_plan = _allocate_episode_broll_plan(long_scenes, broll_pool)
    long_mix_wav, long_timings = _mix_master_audio(
        long_scenes,
        tts_map,
        work_dir / "long_master_audio.wav",
        huh_sfx_path=huh_sfx,
        inter_pause_sec=0.22,
        bgm_gain_db=-31.5,
        is_short=False,
    )
    long_beats_map, long_sheets_map = _prerender_all_scene_assets(
        long_scenes, citations_by_id, default_cite, ai_images, 1920, 1080, work_dir, "long"
    )

    def _build_long_idx(i_sc: tuple[int, SceneSpec]) -> tuple[int, Path]:
        i, sc = i_sc
        start_t, _ = long_timings[i]
        next_start = (
            long_timings[i + 1][0]
            if i + 1 < len(long_timings)
            else (long_timings[i][1] + 0.32)
        )
        slot_dur = round(next_start - start_t, 3)
        clip = _render_long_scene_clip(
            i,
            sc,
            long_beats_map[sc.scene_id],
            long_sheets_map.get(sc.scene_id),
            broll_pool,
            meme_clips,
            tts_map[sc.scene_id],
            slot_dur,
            work_dir,
            scene_broll_slots=long_broll_plan.get(sc.scene_id),
            unique_ai_photo=ai_images.get(sc.scene_id),
            corner_wm=long_corner_wm,
        )
        return i, clip

    with ThreadPoolExecutor(max_workers=_compose_max_workers()) as pool:
        rendered_long = list(pool.map(_build_long_idx, list(enumerate(long_scenes))))
    rendered_long.sort(key=lambda x: x[0])
    long_clips = [c for _, c in rendered_long]

    long_concat_txt = work_dir / "long_concat.txt"
    long_concat_txt.write_text(
        "\n".join(f"file '{c.resolve()}'" for c in long_clips) + "\n",
        encoding="utf-8",
    )
    long_video_only = work_dir / "long_video_only.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(long_concat_txt), "-c", "copy", str(long_video_only)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    long_final_mp4 = out_dir / "long_episode_1080p.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(long_video_only),
            "-i",
            str(long_mix_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-shortest",
            "-movflags",
            "+faststart",
            str(long_final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    long_srt = _export_srt(long_scenes, tts_map, long_timings, out_dir / "long_episode.zh-TW.srt")

    # === 2. COMPOSE 9:16 TRAFFIC-PUSH SHORT VIDEO ===
    short_scenes = blueprint.short_video.scenes
    short_mix_wav, short_timings = _mix_master_audio(
        short_scenes,
        tts_map,
        work_dir / "short_master_audio.wav",
        huh_sfx_path=huh_sfx,
        inter_pause_sec=0.12,
        bgm_gain_db=-25.0,
        is_short=True,
    )
    short_beats_map, short_sheets_map = _prerender_all_scene_assets(
        short_scenes, citations_by_id, default_cite, ai_images, 1080, 1280, work_dir, "short"
    )
    short_header_img = _render_short_header_banner(
        1080,
        300,
        blueprint.short_video.top_hook_line1,
        blueprint.short_video.top_hook_line2,
        blueprint.short_video.hook_line2_color,
    )

    def _build_short_idx(i_sc: tuple[int, SceneSpec]) -> tuple[int, Path]:
        i, sc = i_sc
        start_t, _ = short_timings[i]
        next_start = (
            short_timings[i + 1][0]
            if i + 1 < len(short_timings)
            else (short_timings[i][1] + 0.32)
        )
        slot_dur = round(next_start - start_t, 3)
        clip = _render_short_scene_clip(
            i,
            sc,
            short_beats_map[sc.scene_id],
            short_sheets_map.get(sc.scene_id),
            broll_pool,
            meme_clips,
            short_header_img,
            tts_map[sc.scene_id],
            slot_dur,
            work_dir,
            disclaimer_en,
            corner_wm=short_corner_wm,
        )
        return i, clip

    with ThreadPoolExecutor(max_workers=_compose_max_workers()) as pool:
        rendered_short = list(pool.map(_build_short_idx, list(enumerate(short_scenes))))
    rendered_short.sort(key=lambda x: x[0])
    short_clips = [c for _, c in rendered_short]

    short_concat_txt = work_dir / "short_concat.txt"
    short_concat_txt.write_text(
        "\n".join(f"file '{c.resolve()}'" for c in short_clips) + "\n",
        encoding="utf-8",
    )
    short_video_only = work_dir / "short_video_only.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(short_concat_txt), "-c", "copy", str(short_video_only)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    short_final_mp4 = out_dir / "short_promo_1080x1920.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(short_video_only),
            "-i",
            str(short_mix_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-shortest",
            "-movflags",
            "+faststart",
            str(short_final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    short_srt = _export_srt(short_scenes, tts_map, short_timings, out_dir / "short_promo.zh-TW.srt")

    (out_dir / "youtube_long_description.txt").write_text(blueprint.long_description, encoding="utf-8")
    (out_dir / "youtube_short_description.txt").write_text(blueprint.short_description, encoding="utf-8")

    # Generate high-CTR 16:9 YouTube thumbnail (1280x720 JPEG < 2MB)
    from unicorn_roar.visuals.thumbnail_gen import generate_episode_thumbnail

    long_thumb_path = generate_episode_thumbnail(
        run_dir,
        blueprint=blueprint,
        ai_images=ai_images,
        output_path=out_dir / "long_thumbnail_1280x720.jpg",
        force=True,
    )

    return {
        "long_video_path": str(long_final_mp4),
        "long_srt_path": str(long_srt),
        "long_thumbnail_path": str(long_thumb_path),
        "long_duration_sec": round(long_timings[-1][1] + 0.32, 2),
        "short_video_path": str(short_final_mp4),
        "short_srt_path": str(short_srt),
        "short_duration_sec": round(short_timings[-1][1] + 0.32, 2),
    }
