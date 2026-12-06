"""High-CTR 16:9 YouTube Thumbnail Generator (1280x720, < 2MB) for Multi-Brand Channels.

Generates channel-styled investigative data-audit thumbnails aligned with
`刺蝟不買單 (@hedgehog-audit)` and `獨角獸那麼叫 (@unicorn-roar)` visual identity:
- 1280x720 RGB JPEG (< 1.8 MB for YouTube Data API `thumbnails.set` 2 MB limit)
- Right-weighted episode AI visual or video frame + left editorial dark scrim
- Brand-matched red (#E50914) & electric yellow (#FFE600) diagonal laser accents
- Auto-distilled 2-line giant mobile-legible Traditional Chinese headline + stat chip
- Brand avatar lockup (bottom-left) + tilted audit stamp (top-right)
- Strict bottom-right safe zone (clear of YouTube's duration badge)
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

from unicorn_roar.config import (
    REPO_ROOT,
    get_active_brand,
    load_channel_profile,
    resolve_brand_id,
)

THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_THUMB_BYTES = 1_850_000  # Keep safely under YouTube's 2 MB (2,097,152 bytes) limit

PILLAR_BADGES: dict[str, tuple[str, str]] = {
    "food_labeling": ("食安標示揭密", "標示真相"),
    "consumer_pricing": ("消費物價核對", "拒絕盤子"),
    "wage_labor_stats": ("薪資勞動真相", "數據拆解"),
    "industry_policy": ("產業政策深挖", "翻開總帳"),
    "macro_housing_policy": ("居住經濟拆解", "數據揭密"),
}

_STAT_PATTERN = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?(?:\s*(?:億|萬|兆|%|％|倍|成|年|元|件|項|週|天|歲|層)))"
)


def _load_tc_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the sharpest Traditional Chinese bold/black font available on Ubuntu or macOS."""
    candidates: list[tuple[str, int | None]] = [
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 3),  # Noto Sans CJK TC Bold
        ("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc", 3),
        ("/System/Library/Fonts/PingFang.ttc", None),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ]
    for path_str, fixed_idx in candidates:
        p = Path(path_str)
        if not p.exists():
            continue
        if fixed_idx is not None:
            try:
                f = ImageFont.truetype(str(p), size=size, index=fixed_idx)
                return f
            except Exception:
                pass
        # Probe TTC indices to prefer Traditional Chinese Semibold/Bold
        best_font = None
        for idx in range(12):
            try:
                f = ImageFont.truetype(str(p), size=size, index=idx)
            except Exception:
                break
            family, style = f.getname()
            fam_u = (family or "").upper()
            sty_u = (style or "").upper()
            if "TC" in fam_u and any(w in sty_u for w in ("BLACK", "HEAVY", "BOLD", "SEMIBOLD")):
                return f
            if "TC" in fam_u and "MEDIUM" in sty_u and best_font is None:
                best_font = f
            elif best_font is None:
                best_font = f
        if best_font is not None:
            return best_font
    return ImageFont.load_default()


def _clean_hook_line(text: str, max_chars: int = 11) -> str:
    s = re.sub(r"#[^\s#]+", "", str(text or "")).strip()
    s = re.sub(r"\s+", "", s)
    s = s.strip("，、：:；;｜|「」『』《》")
    if len(s) <= max_chars:
        return s
    # Prefer cutting cleanly at punctuation boundary
    clauses = [c.strip() for c in re.split(r"[，、；;｜|：:]", s) if c.strip()]
    if clauses and 4 <= len(clauses[0]) <= max_chars:
        return clauses[0]
    return s[:max_chars]


def _extract_stat_chip(title: str, hook1: str, hook2: str) -> str | None:
    """Pull one punchy standout number (e.g. '300億', '17.5%', '60年') for the stat chip."""
    for src in (title, hook1, hook2):
        matches = _STAT_PATTERN.findall(src or "")
        for m in matches:
            tok = re.sub(r"\s+", "", m).replace("％", "%")
            # Avoid bare years like 2026年 unless nothing better exists
            if re.fullmatch(r"20\d{2}年", tok):
                continue
            if 2 <= len(tok) <= 7:
                return tok
    for src in (title, hook1, hook2):
        matches = _STAT_PATTERN.findall(src or "")
        for m in matches:
            tok = re.sub(r"\s+", "", m).replace("％", "%")
            if 2 <= len(tok) <= 7:
                return tok
    return None


def _extract_sub_punch(title: str, line1: str, line2: str, pillar: str) -> str:
    """Extract a short 4-9 char punchy kicker bar beneath the 2-line headline."""
    clean_t = re.sub(r"#[^\s#]+", "", title or "").strip()
    parts = [p.strip() for p in re.split(r"[？！?!，、；;｜|]", clean_t) if len(p.strip()) >= 4]
    existing = f"{line1}{line2}"
    for p in reversed(parts):
        cand = p[:10].strip()
        if 4 <= len(cand) <= 10:
            # Ensure it adds fresh punch rather than repeating line1/line2 verbatim
            overlap = sum(1 for ch in cand if ch in existing)
            if overlap / max(len(cand), 1) < 0.65:
                return cand + ("？" if "誰" in cand or "哪" in cand or "嗎" in cand or "為何" in cand else "！")
    fallback_map = {
        "food_labeling": "法規漏洞全拆解",
        "consumer_pricing": "帳本算給你看",
        "wage_labor_stats": "官方數據照妖鏡",
        "industry_policy": "納稅錢去哪了？",
        "macro_housing_policy": "制度真相公開",
    }
    return fallback_map.get(pillar, "公開數據核對")


def extract_thumbnail_copy(
    *,
    long_title: str,
    pillar: str = "",
    top_hook_line1: str = "",
    top_hook_line2: str = "",
) -> dict[str, str]:
    """Distill episode title & hooks into balanced high-CTR thumbnail typography lines."""
    badge, stamp = PILLAR_BADGES.get(pillar, ("公開數據拆解", "數據核對"))
    l1 = _clean_hook_line(top_hook_line1, max_chars=11)
    l2 = _clean_hook_line(top_hook_line2, max_chars=11)

    if not l1 or not l2:
        clean_title = re.sub(r"#[^\s#]+", "", long_title or "").strip()
        clauses = [c.strip() for c in re.split(r"[？！?!，、；;｜|]", clean_title) if len(c.strip()) >= 4]
        if not l1:
            l1 = _clean_hook_line(clauses[0] if clauses else clean_title, max_chars=10)
            if l1 and l1[-1] not in "？！?!":
                l1 += "？"
        if not l2:
            src2 = clauses[1] if len(clauses) > 1 else (clean_title[len(l1) :] or "真相全拆解")
            l2 = _clean_hook_line(src2, max_chars=10)
            if l2 and l2[-1] not in "？！?!":
                l2 += "！"

    stat_chip = _extract_stat_chip(long_title, l1, l2) or ""
    sub_punch = _extract_sub_punch(long_title, l1, l2, pillar)
    return {
        "pillar_badge": badge,
        "stamp_text": stamp,
        "line1": l1,
        "line2": l2,
        "stat_chip": stat_chip,
        "sub_punch": sub_punch,
    }


def _score_candidate_image(img_path: Path) -> float:
    """Score visual richness so we choose a vivid, high-contrast documentary/AI hero frame."""
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            if w < 400 or h < 300:
                return -1.0
            aspect_bonus = 20.0 if (w / max(h, 1)) >= 1.4 else 0.0
            rgb = im.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
            st = ImageStat.Stat(rgb)
            std_mean = sum(st.stddev) / 3.0
            lum = 0.299 * st.mean[0] + 0.587 * st.mean[1] + 0.114 * st.mean[2]
            # Avoid near-black or washed-out pure white frames (e.g. plain text cards)
            if lum < 25.0 or lum > 235.0:
                return aspect_bonus + std_mean * 0.2
            return aspect_bonus + std_mean
    except Exception:
        return -1.0


def _pick_hero_background(
    run_dir: Path,
    ai_images: dict[str, Path] | None = None,
) -> Image.Image | None:
    """Select the best episode visual from AI scenes or extract a frame from the Long MP4."""
    candidates: list[Path] = []
    if ai_images:
        for sid, p in sorted(ai_images.items()):
            path = Path(p)
            if path.is_file() and str(sid).startswith("L"):
                candidates.append(path)
        for sid, p in sorted(ai_images.items()):
            path = Path(p)
            if path.is_file() and path not in candidates:
                candidates.append(path)

    vis_dir = run_dir / "visuals"
    if vis_dir.is_dir():
        for p in sorted(vis_dir.glob("L*.png")) + sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg")):
            if p not in candidates and p.stat().st_size > 15_000:
                candidates.append(p)

    best_path: Path | None = None
    best_score = -1.0
    for cand in candidates[:18]:
        sc = _score_candidate_image(cand)
        if sc > best_score:
            best_score = sc
            best_path = cand

    if best_path is not None and best_score >= 18.0:
        try:
            return Image.open(best_path).convert("RGB")
        except Exception:
            pass

    # Fallback: extract a vivid opening frame from the rendered Long MP4
    long_mp4 = run_dir / "output" / "long_episode_1080p.mp4"
    if long_mp4.is_file() and long_mp4.stat().st_size > 100_000:
        tmp_frame = run_dir / "temp" / "thumb_video_frame.jpg"
        tmp_frame.parent.mkdir(parents=True, exist_ok=True)
        for ts in ("6.0", "14.0", "2.5"):
            cp = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    ts,
                    "-i",
                    str(long_mp4),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(tmp_frame),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if cp.returncode == 0 and tmp_frame.is_file() and _score_candidate_image(tmp_frame) >= 22.0:
                try:
                    raw_f = Image.open(tmp_frame).convert("RGB")
                    # Crop out top 10% (citation/watermark) and bottom 17% (burned-in subtitles)
                    fw, fh = raw_f.size
                    return raw_f.crop((0, int(fh * 0.10), fw, int(fh * 0.83)))
                except Exception:
                    pass
    return None


def _build_styled_backdrop(hero_img: Image.Image | None) -> Image.Image:
    """Compose a 1280x720 high-impact dark investigative backdrop with red/gold laser streaks."""
    W, H = THUMB_WIDTH, THUMB_HEIGHT
    base = Image.new("RGBA", (W, H), (11, 14, 20, 255))

    if hero_img is not None:
        # Scale to cover and shift slightly right so visual subject shines on right half
        src = ImageEnhance.Brightness(hero_img).enhance(1.08)
        src = ImageEnhance.Contrast(src).enhance(1.18)
        src = ImageEnhance.Color(src).enhance(1.16)
        scale = max(W / src.width, H / src.height)
        nw = int(math.ceil(src.width * scale))
        nh = int(math.ceil(src.height * scale))
        resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
        # Anchor towards right-center so the focal visual stays on the brighter right side
        x0 = max(0, (nw - W) // 2)
        y0 = max(0, (nh - H) // 2)
        cropped = resized.crop((x0, y0, x0 + W, y0 + H)).convert("RGBA")
        # Slight right shift on a dark plate so left headline zone stays deep and ultra-legible
        base.paste(cropped, (140, 0))
        # Blend left 320px smoothly from hero into obsidian base
        left_fill = cropped.crop((0, 0, 200, H)).filter(ImageFilter.GaussianBlur(radius=18))
        base.paste(left_fill.resize((220, H), Image.Resampling.BILINEAR), (0, 0))
    else:
        # Clean architectural dark tech grid backdrop when no hero photo exists
        gdraw = ImageDraw.Draw(base)
        for gx in range(0, W, 64):
            gdraw.line([(gx, 0), (gx, H)], fill=(26, 32, 46, 255), width=1)
        for gy in range(0, H, 64):
            gdraw.line([(0, gy), (W, gy)], fill=(26, 32, 46, 255), width=1)

    # Multi-stop horizontal editorial scrim (deep dark on left 60%, vivid on right 40%)
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(scrim)
    for x in range(W):
        t = x / float(W - 1)
        if t < 0.42:
            alpha = int(244 - t * 38)  # ~244 -> 228
        elif t < 0.72:
            u = (t - 0.42) / 0.30
            alpha = int(228 * (1 - u) + 92 * u)
        else:
            u = (t - 0.72) / 0.28
            alpha = int(92 * (1 - u) + 26 * u)
        sdraw.line([(x, 0), (x, H)], fill=(8, 10, 16, max(0, min(255, alpha))))
    base = Image.alpha_composite(base, scrim)

    # Subtle bottom vignette for crisp brand bar contrast
    vscrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vdraw = ImageDraw.Draw(vscrim)
    for y in range(H - 190, H):
        u = (y - (H - 190)) / 190.0
        a = int(155 * (u**1.5))
        vdraw.line([(0, y), (W, y)], fill=(6, 8, 12, a))
    base = Image.alpha_composite(base, vscrim)

    # Subtle diagonal crimson & amber light streaks echoing youtube_banner_2560x1440.png
    streaks = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(streaks)
    ldraw.line([(-40, 260), (190, -20)], fill=(229, 9, 20, 130), width=5)
    ldraw.line([(-20, 310), (235, -20)], fill=(255, 230, 0, 95), width=2)
    ldraw.line([(W - 210, H + 20), (W + 40, H - 330)], fill=(229, 9, 20, 145), width=6)
    ldraw.line([(W - 245, H + 20), (W + 25, H - 370)], fill=(255, 212, 0, 105), width=2)
    streaks_glow = streaks.filter(ImageFilter.GaussianBlur(radius=6))
    base = Image.alpha_composite(base, streaks_glow)
    base = Image.alpha_composite(base, streaks)

    # Crisp 8px crimson accent bar along very top edge
    top_draw = ImageDraw.Draw(base)
    top_draw.rectangle([0, 0, W, 8], fill=(229, 9, 20, 255))
    return base


def _fit_font_for_width(text: str, max_width: int, max_size: int, min_size: int = 58) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    for sz in range(max_size, min_size - 1, -2):
        font = _load_tc_bold_font(sz)
        bbox = dummy.textbbox((0, 0), text, font=font, stroke_width=8)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
    return _load_tc_bold_font(min_size)


def _draw_stroked_shadow_text(
    canvas: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    stroke_fill: tuple[int, int, int, int] = (7, 9, 14, 255),
    stroke_width: int = 9,
) -> tuple[int, int, int, int]:
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    sdraw.text(
        (xy[0] + 5, xy[1] + 8),
        text,
        font=font,
        fill=(0, 0, 0, 215),
        stroke_width=stroke_width + 2,
        stroke_fill=(0, 0, 0, 215),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=5))
    canvas.alpha_composite(shadow_layer)

    draw = ImageDraw.Draw(canvas)
    draw.text(
        xy,
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )
    return draw.textbbox(xy, text, font=font, stroke_width=stroke_width)


def _draw_tilted_stamp(canvas: Image.Image, text: str) -> None:
    """Draw a crisp upper-right tilted red audit stamp (keeps bottom-right duration zone clear)."""
    font = _load_tc_bold_font(34)
    dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tb = dummy.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 26, 14
    sw, sh = tw + pad_x * 2 + 20, th + pad_y * 2 + 20

    stamp = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(stamp)
    sdraw.rounded_rectangle([4, 4, sw - 5, sh - 5], radius=10, fill=(14, 16, 22, 185), outline=(229, 9, 20, 240), width=5)
    sdraw.rounded_rectangle([12, 12, sw - 13, sh - 13], radius=6, outline=(255, 70, 80, 175), width=2)
    tx = (sw - tw) // 2 - tb[0]
    ty = (sh - th) // 2 - tb[1]
    sdraw.text((tx, ty), text, font=font, fill=(255, 84, 88, 255))

    rotated = stamp.rotate(8, expand=True, resample=Image.Resampling.BICUBIC)
    rx = THUMB_WIDTH - rotated.width - 42
    ry = 36
    canvas.alpha_composite(rotated, (rx, ry))


def _load_brand_avatar(profile: dict[str, Any], size: int = 86) -> Image.Image | None:
    branding = profile.get("branding") or {}
    rel_candidates = [
        (branding.get("corner_watermark") or {}).get("image_path"),
        branding.get("avatar_logo"),
    ]
    for rel in rel_candidates:
        if not rel:
            continue
        p = Path(rel) if Path(rel).is_absolute() else (REPO_ROOT / rel)
        if not p.is_file():
            continue
        try:
            raw = Image.open(p).convert("RGBA")
            resized = raw.resize((size, size), Image.Resampling.LANCZOS)
            # Apply clean circular mask with crisp white ring
            mask = Image.new("L", (size, size), 0)
            ImageDraw.Draw(mask).ellipse([2, 2, size - 3, size - 3], fill=255)
            out = Image.new("RGBA", (size + 8, size + 8), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(out)
            odraw.ellipse([0, 0, size + 7, size + 7], fill=(16, 20, 28, 255), outline=(255, 230, 0, 235), width=3)
            out.paste(resized, (4, 4), mask)
            return out
        except Exception:
            continue
    return None


def _save_jpeg_under_limit(img: Image.Image, output_path: Path, max_bytes: int = MAX_THUMB_BYTES) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    for q in (94, 90, 85, 80, 72):
        rgb.save(output_path, format="JPEG", quality=q, optimize=True, progressive=True)
        if output_path.stat().st_size <= max_bytes:
            return output_path
    return output_path


def generate_episode_thumbnail(
    run_dir: Path,
    *,
    blueprint: Any | None = None,
    ai_images: dict[str, Path] | None = None,
    brand: str | None = None,
    output_path: Path | None = None,
    force: bool = False,
) -> Path:
    """Generate a high-CTR 1280x720 YouTube thumbnail JPEG for an episode run."""
    run_path = Path(run_dir).resolve()
    out_file = output_path or (run_path / "output" / "long_thumbnail_1280x720.jpg")
    if out_file.is_file() and out_file.stat().st_size > 15_000 and not force:
        return out_file

    bp_dict: dict[str, Any] = {}
    if blueprint is not None:
        bp_dict = blueprint.model_dump() if hasattr(blueprint, "model_dump") else dict(blueprint)
    else:
        bp_file = run_path / "03_episode_blueprint.json"
        if bp_file.is_file():
            try:
                bp_dict = json.loads(bp_file.read_text(encoding="utf-8"))
            except Exception:
                bp_dict = {}

    summary_dict: dict[str, Any] = {}
    sum_file = run_path / "06_run_summary.json"
    if sum_file.is_file():
        try:
            summary_dict = json.loads(sum_file.read_text(encoding="utf-8"))
        except Exception:
            summary_dict = {}

    resolved_brand = resolve_brand_id(brand or summary_dict.get("brand") or get_active_brand())
    profile = load_channel_profile(resolved_brand)
    ch_name = str((profile.get("channel") or {}).get("name") or resolved_brand)

    long_title = str(
        summary_dict.get("long_title")
        or (bp_dict.get("long_video") or {}).get("title")
        or bp_dict.get("topic")
        or run_path.name
    )
    pillar = str(
        bp_dict.get("pillar")
        or (summary_dict.get("selected_topic") or {}).get("pillar")
        or ""
    )
    sv = bp_dict.get("short_video") or {}
    copy = extract_thumbnail_copy(
        long_title=long_title,
        pillar=pillar,
        top_hook_line1=str(sv.get("top_hook_line1") or ""),
        top_hook_line2=str(sv.get("top_hook_line2") or ""),
    )

    hero = _pick_hero_background(run_path, ai_images=ai_images)
    canvas = _build_styled_backdrop(hero)
    draw = ImageDraw.Draw(canvas)

    left_x = 58
    max_text_w = 820

    # --- Row 1: Top Eyebrow Pillar Badge + Standout Stat Chip ---
    badge_font = _load_tc_bold_font(32)
    b_box = draw.textbbox((0, 0), copy["pillar_badge"], font=badge_font)
    bw, bh = b_box[2] - b_box[0], b_box[3] - b_box[1]
    pill_h = bh + 22
    pill_w = bw + 44
    eyebrow_y = 46
    draw.rounded_rectangle(
        [left_x, eyebrow_y, left_x + pill_w, eyebrow_y + pill_h],
        radius=8,
        fill=(229, 9, 20, 255),
    )
    draw.text(
        (left_x + 22 - b_box[0], eyebrow_y + 11 - b_box[1]),
        copy["pillar_badge"],
        font=badge_font,
        fill=(255, 255, 255, 255),
    )

    if copy["stat_chip"]:
        stat_txt = copy["stat_chip"]
        stat_font = _load_tc_bold_font(34)
        sb = draw.textbbox((0, 0), stat_txt, font=stat_font)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        sx = left_x + pill_w + 16
        draw.rounded_rectangle(
            [sx, eyebrow_y, sx + sw + 38, eyebrow_y + pill_h],
            radius=8,
            fill=(255, 230, 0, 255),
        )
        draw.text(
            (sx + 19 - sb[0], eyebrow_y + (pill_h - sh) // 2 - sb[1]),
            stat_txt,
            font=stat_font,
            fill=(11, 14, 20, 255),
        )

    # --- Row 2: Giant 2-Line High-CTR Headline (White + Blazing Yellow) ---
    f1 = _fit_font_for_width(copy["line1"], max_width=max_text_w, max_size=102, min_size=64)
    f2 = _fit_font_for_width(copy["line2"], max_width=max_text_w, max_size=110, min_size=68)

    y1 = 138
    b1 = _draw_stroked_shadow_text(
        canvas,
        (left_x, y1),
        copy["line1"],
        font=f1,
        fill=(255, 255, 255, 255),
        stroke_width=9,
    )
    y2 = max(y1 + 126, b1[3] + 22)
    b2 = _draw_stroked_shadow_text(
        canvas,
        (left_x, y2),
        copy["line2"],
        font=f2,
        fill=(255, 230, 0, 255),
        stroke_width=10,
    )

    # --- Row 3: Sharp Crimson Sub-Punch Tag ---
    if copy["sub_punch"]:
        sub_font = _load_tc_bold_font(40)
        sub_txt = copy["sub_punch"]
        spb = draw.textbbox((0, 0), sub_txt, font=sub_font)
        spw, sph = spb[2] - spb[0], spb[3] - spb[1]
        sy = min(492, max(y2 + 132, b2[3] + 28))
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(
            [left_x, sy, left_x + spw + 46, sy + sph + 24],
            radius=8,
            fill=(20, 24, 34, 235),
            outline=(229, 9, 20, 255),
            width=4,
        )
        draw.rectangle([left_x, sy, left_x + 12, sy + sph + 24], fill=(229, 9, 20, 255))
        draw.text(
            (left_x + 28 - spb[0], sy + 12 - spb[1]),
            sub_txt,
            font=sub_font,
            fill=(255, 255, 255, 255),
        )

    # --- Upper-Right Tilted Investigative Stamp ---
    _draw_tilted_stamp(canvas, copy["stamp_text"])

    # --- Bottom-Left Brand Lockup (keeps bottom-right x>=1030, y>=610 100% clear) ---
    brand_y = 594
    bx = left_x
    avatar = _load_brand_avatar(profile, size=76)
    if avatar is not None:
        canvas.alpha_composite(avatar, (bx, brand_y))
        bx += avatar.width + 18

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([bx, brand_y + 10, bx + 7, brand_y + 72], fill=(229, 9, 20, 255))
    bx += 20
    name_font = _load_tc_bold_font(40)
    tag_font = _load_tc_bold_font(21)
    draw.text((bx, brand_y + 6), ch_name, font=name_font, fill=(255, 255, 255, 255))
    draw.text((bx, brand_y + 54), "拆解公開數據 ｜ 核對法規條文", font=tag_font, fill=(205, 212, 224, 235))

    return _save_jpeg_under_limit(canvas, out_file)
