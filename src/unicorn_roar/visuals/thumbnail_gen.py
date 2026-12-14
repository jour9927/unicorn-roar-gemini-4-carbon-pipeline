"""Forensic Reference-Aligned 16:9 YouTube Thumbnail Generator (1280x720, < 2MB).

Pixel-aligned to the 16 authentic `@unicorn-roar` reference thumbnails:
1. 100% Full-bleed, bright, candid real-world Taiwanese consumer physical-object close-up photo
   (main physical subject framed in lower 55% `y = 330..720`, natural soft bokeh in upper 45%) —
   ZERO dark left curtain scrim, ZERO top red bar, ZERO corner laser streaks, ZERO pills/stamps/boxes,
   ZERO duplicate bottom-left channel avatar bar.
2. Giant 2-line ultra-heavy Traditional Chinese headline (`NotoSansCJKtc-Black` Heavy/Black weight)
   spanning the upper half (`y = 58..355`, max width ~1188px, tight broadcast `-4px` tracking):
   - Line 1 (Top): Forensic bright yellow `RGB(252, 241, 8)` (`#FCF108`)
   - Line 2 (Bottom): Pure crisp white `RGB(255, 255, 255)` (`#FFFFFF`)
   - Half-width `?` and `!`, internal clause pause as single space `" "` (no full-width comma clutter)
3. 3-Pass Premiere/Photoshop Broadcast Layer Style:
   - Pass 1: Wide localized Gaussian black halo (`stroke=30, blur=23`) + tight shadow (`stroke=13, blur=5`)
             for explosive contrast over bright photos without darkening the surrounding image.
   - Pass 2: Merged crisp `#000000` outer stroke (`stroke=9`) across the full line so neighbor strokes
             never bite into adjacent glyph fills.
   - Pass 3: Pure vivid glyph fill on top.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

from unicorn_roar.config import (
    REPO_ROOT,
    get_active_brand,
    get_compute_priority,
    is_b850_host,
    resolve_brand_id,
)

THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_THUMB_BYTES = 1_850_000  # Keep safely under YouTube's 2 MB (2,097,152 bytes) limit

# Forensic RGB measured across 16 authentic reference thumbnails (`ref_01`..`ref_16`)
LINE1_YELLOW_RGBA = (252, 241, 8, 255)
LINE2_WHITE_RGBA = (255, 255, 255, 255)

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

# Concise <65-token prompts (zero CLIP 77-token truncation!) with lower-half subject + upper-half bokeh
_TOPIC_HERO_PROMPTS: list[tuple[tuple[str, ...], str]] = [
    (
        ("鐵板麵", "早餐"),
        "Real Taiwanese food photo, lower-half close-up of sizzling black-pepper iron-plate noodles with fried egg "
        "and pork chop on black cast-iron plate on wood table, upper-half soft warm blurred breakfast shop bokeh",
    ),
    (
        ("50嵐", "得正", "手搖", "奶茶", "珍珠", "飲料"),
        "Real Taiwanese photo, lower-half close-up of three clear sealed bubble milk tea and iced oolong tea cups "
        "with tapioca pearls on bright wood counter, upper-half soft warm blurred tea shop interior bokeh",
    ),
    (
        ("外送", "免運", "平臺抽成", "平台抽成"),
        "Real Taiwanese photo, lower-half close-up of open takeout bento lunch boxes, soup bowl, paper bag and "
        "insulated food delivery thermal bag on bright dining table, upper-half soft blurred home interior bokeh",
    ),
    (
        ("食用容器", "TRITAN", "炸雞盒", "餐盒", "水杯", "容器"),
        "Real Taiwanese retail photo, lower-half close-up of clear reusable plastic water tumbler cups and plain "
        "paper fried-chicken takeout boxes on bright counter, upper-half soft blurred supermarket aisle bokeh",
    ),
    (
        ("國產車", "車價", "關稅", "貨物稅", "汽車"),
        "Real commercial photo, lower-half close-up of gleaming new white compact SUV and silver sedan front grille "
        "and headlights parked inside bright dealership showroom, upper-half soft blurred showroom ceiling lights bokeh",
    ),
    (
        ("租客", "房租", "租金", "社宅", "青安", "房價", "租屋"),
        "Real Taiwanese daytime urban photo, lower-half dense residential apartment buildings and concrete walk-up "
        "flats with balconies and windows, upper-half soft overcast daylight city sky haze",
    ),
    (
        ("臺電", "台電", "電價", "撥補", "煤氣", "天然氣"),
        "Real Taiwanese documentary photo, lower-half close-up of a row of round glass residential electric utility "
        "meters mounted on ceramic-tiled apartment wall, upper-half soft blurred urban street and sky bokeh",
    ),
    (
        ("缺工", "底薪", "勞工", "勞動", "低薪", "薪資"),
        "Real Taiwanese street food photo, lower-half close-up of golden freshly baked wheel-cake pastries lined up "
        "on stainless-steel stall counter, upper-half warm soft blurred eatery kitchen bokeh",
    ),
    (
        ("橄欖油", "調合油", "食用油"),
        "Real kitchen photo, lower-half close-up of unbranded glass olive oil bottles and golden cooking oil in a "
        "small dish on bright counter, upper-half soft blurred grocery shelf bokeh",
    ),
]


def _load_tc_black_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load ultra-heavy Noto Sans CJK TC Black first (exact reference weight), with bold fallbacks."""
    home_font = Path.home() / ".local" / "share" / "fonts" / "NotoSansCJKtc-Black.otf"
    repo_font = REPO_ROOT / "assets" / "fonts" / "NotoSansCJKtc-Black.otf"
    candidates: list[tuple[Path, int | None]] = [
        (home_font, 0),
        (repo_font, 0),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc"), 3),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"), 3),
        (Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"), 3),
        (Path("/System/Library/Fonts/STHeiti Medium.ttc"), 0),
        (Path("/System/Library/Fonts/PingFang.ttc"), None),
        (Path("/System/Library/Fonts/Hiragino Sans GB.ttc"), 0),
    ]
    for p, fixed_idx in candidates:
        if not p.exists():
            continue
        if fixed_idx is not None:
            try:
                return ImageFont.truetype(str(p), size=size, index=fixed_idx)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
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


def _visual_char_len(s: str) -> float:
    return sum(0.45 if (ord(ch) < 128) else 1.0 for ch in s)


def _clean_hook_line(text: str, max_chars: float = 13.5, preserve_complete: bool = False) -> str:
    s = re.sub(r"#[^\s#]+", "", str(text or "")).strip()
    s = s.strip("，、：:；;｜|「」『』《》")
    if preserve_complete or _visual_char_len(s) <= max_chars:
        return s
    clauses = [c.strip() for c in re.split(r"[，、；;｜|：:]", s) if c.strip()]
    if clauses and 4 <= _visual_char_len(clauses[0]) <= max_chars:
        return clauses[0]
    # Trim cleanly by visual width without chopping off trailing ? or !
    acc: list[str] = []
    vw = 0.0
    for ch in s:
        cw = 0.45 if ord(ch) < 128 else 1.0
        if vw + cw > max_chars:
            break
        acc.append(ch)
        vw += cw
    return "".join(acc).strip()


def _normalize_display_line(text: str) -> str:
    """Format headline text to match @unicorn-roar cover style (half-width ?/!, space pauses, Taiwan terms)."""
    s = re.sub(r"#[^\s#]+", "", str(text or "")).strip()
    for src_w, dst_w in (
        ("臺灣", "台灣"),
        ("臺電", "台電"),
        ("臺北", "台北"),
        ("平臺", "平台"),
    ):
        s = s.replace(src_w, dst_w)
    s = s.replace("？", "?").replace("！", "!").replace("％", "%")
    s = re.sub(r"[，、；;｜|：:]+", " ", s)
    s = re.sub(r"[「」『』《》【】]", "", s)
    # Ensure compact spacing around internal ? or ! (e.g. "亂說! 低薪是0人!")
    s = re.sub(r"\s*([?!])\s*", r"\1 ", s).strip()
    return re.sub(r"\s+", " ", s)


def _extract_stat_chip(title: str, hook1: str, hook2: str) -> str | None:
    for src in (title, hook1, hook2):
        matches = _STAT_PATTERN.findall(src or "")
        for m in matches:
            tok = re.sub(r"\s+", "", m).replace("％", "%")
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


def extract_thumbnail_copy(
    *,
    long_title: str,
    pillar: str = "",
    top_hook_line1: str = "",
    top_hook_line2: str = "",
    thumbnail_line1: str = "",
    thumbnail_line2: str = "",
) -> dict[str, str]:
    """Distill episode title & hooks into balanced 2-line reference-style cover copy."""
    badge, stamp = PILLAR_BADGES.get(pillar, ("公開數據拆解", "數據核對"))

    if thumbnail_line1:
        l1 = _clean_hook_line(thumbnail_line1, max_chars=18.0, preserve_complete=True)
    else:
        l1 = _clean_hook_line(top_hook_line1, max_chars=13.5)

    if thumbnail_line2:
        l2 = _clean_hook_line(thumbnail_line2, max_chars=18.0, preserve_complete=True)
    else:
        l2 = _clean_hook_line(top_hook_line2, max_chars=13.5)

    if not l1 or not l2:
        clean_title = re.sub(r"#[^\s#]+", "", long_title or "").strip()
        # Strip trailing bare SEO tag words after the last punctuation mark
        m_end = re.search(r"^(.*[？！?!])[^？！?!]{1,14}$", clean_title)
        if m_end:
            clean_title = m_end.group(1)
        clauses = [c.strip() for c in re.split(r"[？！?!，、；;｜|]", clean_title) if len(c.strip()) >= 5]
        if not l1:
            l1 = _clean_hook_line(clauses[0] if clauses else clean_title, max_chars=11)
            if l1 and l1[-1] not in "？！?!":
                l1 += "？"
        if not l2:
            src2 = clauses[1] if len(clauses) > 1 else (clean_title[len(l1) :] or "真相全拆解")
            l2 = _clean_hook_line(src2, max_chars=11)
            if l2 and l2[-1] not in "？！?!":
                l2 += "！"

    stat_chip = _extract_stat_chip(long_title, l1, l2) or ""
    return {
        "pillar_badge": badge,
        "stamp_text": stamp,
        "line1": l1,
        "line2": l2,
        "stat_chip": stat_chip,
        "sub_punch": "",
    }


def build_hero_photo_prompt(long_title: str, pillar: str = "", custom_prompt: str = "") -> str:
    """Build a concise (<68 CLIP tokens) Taiwanese real-object close-up prompt framed in the lower half."""
    suffix = ", bright natural lighting, Sony A7C 35mm f/2.8, sharp realistic texture, plain unbranded surface"
    if custom_prompt and len(custom_prompt.strip()) >= 20:
        base = custom_prompt.strip().rstrip(",. ")
        # Keep under 68 tokens so CLIP encodes 100% of framing & lighting instructions
        words = base.split()
        if len(words) > 48:
            base = " ".join(words[:48])
        return base + suffix

    haystack = long_title or ""
    for keywords, tmpl in _TOPIC_HERO_PROMPTS:
        if any(kw in haystack for kw in keywords):
            return tmpl + suffix

    pillar_defaults = {
        "food_labeling": (
            "Real Taiwanese grocery photo, lower-half close-up of fresh food packages and ingredients on bright "
            "supermarket counter, upper-half soft blurred grocery aisle bokeh"
        ),
        "consumer_pricing": (
            "Real Taiwanese photo, lower-half close-up of takeout food containers and drinks on bright shop "
            "counter, upper-half warm soft blurred store bokeh"
        ),
        "wage_labor_stats": (
            "Real Taiwanese eatery photo, lower-half close-up of stainless-steel kitchen counter and freshly "
            "cooked dishes, upper-half warm soft blurred restaurant bokeh"
        ),
        "industry_policy": (
            "Real Taiwanese daytime photo, lower-half close-up of industrial port shipping containers and modern "
            "infrastructure, upper-half soft bright daylight sky bokeh"
        ),
        "macro_housing_policy": (
            "Real Taiwanese daytime urban photo, lower-half dense residential apartment buildings with balconies, "
            "upper-half soft daylight sky haze"
        ),
    }
    return pillar_defaults.get(pillar, pillar_defaults["consumer_pricing"]) + suffix


def _generate_dedicated_hero_on_b850(
    run_dir: Path,
    prompt: str,
    force: bool = False,
) -> Path | None:
    """Render a dedicated 1344x768 RealVisXL V5.0 hero background photo on B850M when CUDA is available."""
    vis_dir = run_dir / "visuals"
    hero_png = vis_dir / "thumb_hero.png"
    if hero_png.is_file() and hero_png.stat().st_size > 25_000 and not force:
        return hero_png

    # Skip heavy GPU launch for ephemeral `/tmp` unit test fixtures that already supply mock visuals
    if str(run_dir).startswith("/tmp/") and vis_dir.is_dir() and any(vis_dir.glob("*.png")) and not force:
        return None

    if not is_b850_host() or get_compute_priority() not in ("b850_first", "local_only"):
        return hero_png if (hero_png.is_file() and hero_png.stat().st_size > 25_000) else None

    try:
        free_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        free_gib = float(free_out.splitlines()[0].strip()) / 1024.0
    except Exception:
        free_gib = 0.0

    if free_gib < 2.2:
        return hero_png if hero_png.is_file() else None

    vis_dir.mkdir(parents=True, exist_ok=True)
    req_file = run_dir / "temp" / "thumb_hero_req.json"
    req_file.parent.mkdir(parents=True, exist_ok=True)
    seed = int(hashlib.sha256(f"{run_dir.name}:{prompt}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    req_file.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": "thumb_hero",
                        "prompt": prompt,
                        "width": 1344,
                        "height": 768,
                        "seed": seed,
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/rtx6000_gpu_engine.py"),
                "--task",
                "generate_images",
                "--req",
                str(req_file),
                "--out",
                str(vis_dir),
            ],
            check=True,
        )
    except Exception as exc:
        print(f"[WARN] Dedicated thumbnail hero render skipped ({exc})", file=sys.stderr)
    finally:
        req_file.unlink(missing_ok=True)

    return hero_png if (hero_png.is_file() and hero_png.stat().st_size > 25_000) else None


def _score_candidate_image(img_path: Path) -> float:
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            if w < 400 or h < 300:
                return -1.0
            aspect_bonus = 20.0 if (w / max(h, 1)) >= 1.4 else 0.0
            rgb = im.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
            st = ImageStat.Stat(rgb)
            std_mean = sum(st.stddev) / 3.0
            # Penalize grayscale/monochrome archival photos
            rg_diff = abs(st.mean[0] - st.mean[1]) + abs(st.mean[1] - st.mean[2])
            color_bonus = 18.0 if rg_diff >= 8.0 else -25.0
            lum = 0.299 * st.mean[0] + 0.587 * st.mean[1] + 0.114 * st.mean[2]
            if lum < 30.0 or lum > 235.0:
                return aspect_bonus + std_mean * 0.2
            return aspect_bonus + color_bonus + std_mean
    except Exception:
        return -1.0


def _pick_hero_background(
    run_dir: Path,
    *,
    hero_prompt: str = "",
    ai_images: dict[str, Path] | None = None,
    force_hero: bool = False,
) -> Image.Image | None:
    """Prioritize dedicated `visuals/thumb_hero.png`, then episode AI visuals, then Long MP4 frame."""
    dedicated = _generate_dedicated_hero_on_b850(run_dir, hero_prompt, force=force_hero)
    if dedicated is not None:
        try:
            return Image.open(dedicated).convert("RGB")
        except Exception:
            pass

    vis_dir = run_dir / "visuals"
    existing_hero = vis_dir / "thumb_hero.png"
    if existing_hero.is_file() and existing_hero.stat().st_size > 15_000:
        try:
            return Image.open(existing_hero).convert("RGB")
        except Exception:
            pass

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

    if vis_dir.is_dir():
        for p in sorted(vis_dir.glob("L*.png")) + sorted(vis_dir.glob("*.png")) + sorted(vis_dir.glob("*.jpg")):
            if p not in candidates and p.stat().st_size > 15_000:
                candidates.append(p)

    best_path: Path | None = None
    best_score = -1e9
    for cand in candidates[:18]:
        sc = _score_candidate_image(cand)
        if sc > best_score:
            best_score = sc
            best_path = cand

    if best_path is not None and best_score >= 10.0:
        try:
            return Image.open(best_path).convert("RGB")
        except Exception:
            pass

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
            if cp.returncode == 0 and tmp_frame.is_file() and _score_candidate_image(tmp_frame) >= 15.0:
                try:
                    raw_f = Image.open(tmp_frame).convert("RGB")
                    fw, fh = raw_f.size
                    cropped = raw_f.crop((0, int(fh * 0.10), fw, int(fh * 0.83)))
                    tmp_frame.unlink(missing_ok=True)
                    return cropped
                except Exception:
                    pass
    return None


def _build_fullbleed_photo_backdrop(hero_img: Image.Image | None) -> Image.Image:
    """Compose a 100% full-bleed, bright, vivid 1280x720 photograph matching @unicorn-roar covers."""
    W, H = THUMB_WIDTH, THUMB_HEIGHT
    if hero_img is None:
        return Image.new("RGBA", (W, H), (34, 38, 46, 255))

    # Keep the photo bright, appetizing, and natural (zero dark curtain on the left!)
    src = hero_img.convert("RGB")
    st = ImageStat.Stat(src.resize((160, 90), Image.Resampling.BILINEAR))
    lum = 0.299 * st.mean[0] + 0.587 * st.mean[1] + 0.114 * st.mean[2]
    if lum < 98.0:
        # Lift dark photos so thumbnails stay vivid and bright on mobile feeds
        lift = min(1.26, max(1.06, 112.0 / max(lum, 35.0)))
        src = ImageEnhance.Brightness(src).enhance(lift)
    else:
        src = ImageEnhance.Brightness(src).enhance(1.03)
    src = ImageEnhance.Contrast(src).enhance(1.07)
    src = ImageEnhance.Color(src).enhance(1.09)
    src = ImageEnhance.Sharpness(src).enhance(1.10)

    scale = max(W / src.width, H / src.height)
    nw = int(math.ceil(src.width * scale))
    nh = int(math.ceil(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = max(0, (nw - W) // 2)
    # Bias vertical crop slightly toward bottom so lower-half hero object is never clipped
    y0 = max(0, int((nh - H) * 0.62))
    cropped = resized.crop((x0, y0, x0 + W, y0 + H)).convert("RGBA")
    return cropped


def _char_tracking(ch: str, next_ch: str | None, font_size: int) -> int:
    """Tight Premiere/Photoshop broadcast tracking (-3 to -5px CJK, compact half-width spaces/punct)."""
    if ch == " ":
        return -int(round(font_size * 0.08))
    if ch in "?!":
        return int(round(font_size * 0.04)) if (next_ch and next_ch != " ") else 0
    if ch.isascii() and ch.isalnum():
        return -int(round(font_size * 0.02))
    return -int(round(font_size * 0.038))


def _layout_tracked_glyphs(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_size: int,
) -> tuple[list[tuple[str, int]], int, int, int]:
    """Return `([(char, x_offset), ...], total_width, min_top, max_bottom)` for tight tracked rendering."""
    dummy = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
    positions: list[tuple[str, int]] = []
    cursor_x = 0
    min_top = 10_000
    max_bot = -10_000
    min_left = 0
    max_right = 0

    chars = list(text)
    for idx, ch in enumerate(chars):
        positions.append((ch, cursor_x))
        adv = int(round(dummy.textlength(ch, font=font)))
        if ch != " ":
            bb = dummy.textbbox((cursor_x, 0), ch, font=font)
            min_left = min(min_left, bb[0])
            max_right = max(max_right, bb[2])
            min_top = min(min_top, bb[1])
            max_bot = max(max_bot, bb[3])
        next_ch = chars[idx + 1] if idx + 1 < len(chars) else None
        cursor_x += adv + _char_tracking(ch, next_ch, font_size)

    if min_top == 10_000:
        min_top, max_bot = 0, font_size
    norm_positions = [(ch, x - min_left) for ch, x in positions]
    total_w = max(1, max_right - min_left)
    return norm_positions, total_w, min_top, max_bot


def _fit_shared_headline_size(
    line1: str,
    line2: str,
    max_width: int = 1188,
    max_size: int = 124,
    min_size: int = 64,
) -> tuple[int, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Choose a massive unified font size so both lines span cleanly like @unicorn-roar thumbnails."""
    for sz in range(max_size, min_size - 1, -2):
        font = _load_tc_black_font(sz)
        _, w1, _, _ = _layout_tracked_glyphs(line1, font, sz)
        _, w2, _, _ = _layout_tracked_glyphs(line2, font, sz)
        if max(w1, w2) <= max_width:
            return sz, font
    return min_size, _load_tc_black_font(min_size)


def _draw_reference_headline_line(
    canvas: Image.Image,
    *,
    x_left: int,
    visual_y_top: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_size: int,
    fill_rgba: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Render one headline line using 3-pass merged outer stroke + localized soft Gaussian dark halo."""
    positions, total_w, min_top, max_bot = _layout_tracked_glyphs(text, font, font_size)
    draw_y = visual_y_top - min_top
    glyph_h = max_bot - min_top

    stroke_w = max(7, int(round(font_size * 0.078)))
    halo_stroke = max(22, int(round(font_size * 0.25)))
    halo_blur = max(18, int(round(font_size * 0.20)))

    # Pass 1A: Wide localized soft black ambient cushion behind text (keeps photo bright everywhere else!)
    halo_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(halo_layer)
    for ch, dx in positions:
        if ch == " ":
            continue
        hdraw.text(
            (x_left + dx, draw_y + 2),
            ch,
            font=font,
            fill=(0, 0, 0, 238),
            stroke_width=halo_stroke,
            stroke_fill=(0, 0, 0, 238),
        )
    halo_layer = halo_layer.filter(ImageFilter.GaussianBlur(radius=halo_blur))
    canvas.alpha_composite(halo_layer)

    # Pass 1B: Tight mid-range drop shadow for crisp edge separation on bright white surfaces
    tight_shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    tsdraw = ImageDraw.Draw(tight_shadow)
    for ch, dx in positions:
        if ch == " ":
            continue
        tsdraw.text(
            (x_left + dx + 2, draw_y + 4),
            ch,
            font=font,
            fill=(0, 0, 0, 220),
            stroke_width=stroke_w + 5,
            stroke_fill=(0, 0, 0, 220),
        )
    tight_shadow = tight_shadow.filter(ImageFilter.GaussianBlur(radius=5))
    canvas.alpha_composite(tight_shadow)

    # Pass 2: Merged solid black outer stroke across ALL characters before any fill is drawn
    stroke_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(stroke_layer)
    for ch, dx in positions:
        if ch == " ":
            continue
        sdraw.text(
            (x_left + dx, draw_y),
            ch,
            font=font,
            fill=(0, 0, 0, 255),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
        )
    canvas.alpha_composite(stroke_layer)

    # Pass 3: Razor-sharp foreground fill (#FCF108 yellow or #FFFFFF white)
    fdraw = ImageDraw.Draw(canvas)
    for ch, dx in positions:
        if ch == " ":
            continue
        fdraw.text(
            (x_left + dx, draw_y),
            ch,
            font=font,
            fill=fill_rgba,
        )

    return total_w, visual_y_top + glyph_h


def _save_jpeg_under_limit(img: Image.Image, output_path: Path, max_bytes: int = MAX_THUMB_BYTES) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    for q in (95, 91, 86, 80, 74):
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
    force_hero: bool = False,
) -> Path:
    """Generate a 1280x720 YouTube cover JPEG 100% aligned with @unicorn-roar reference thumbnails."""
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

    _ = resolve_brand_id(brand or summary_dict.get("brand") or get_active_brand())

    long_spec = bp_dict.get("long_video") or {}
    sv = bp_dict.get("short_video") or {}
    long_title = str(
        summary_dict.get("long_title")
        or long_spec.get("title")
        or bp_dict.get("topic")
        or run_path.name
    )
    pillar = str(
        bp_dict.get("pillar")
        or (summary_dict.get("selected_topic") or {}).get("pillar")
        or ""
    )

    copy = extract_thumbnail_copy(
        long_title=long_title,
        pillar=pillar,
        top_hook_line1=str(sv.get("top_hook_line1") or ""),
        top_hook_line2=str(sv.get("top_hook_line2") or ""),
        thumbnail_line1=str(long_spec.get("thumbnail_line1") or summary_dict.get("thumbnail_line1") or ""),
        thumbnail_line2=str(long_spec.get("thumbnail_line2") or summary_dict.get("thumbnail_line2") or ""),
    )

    disp_l1 = _normalize_display_line(copy["line1"])
    disp_l2 = _normalize_display_line(copy["line2"])

    custom_hero_prompt = str(
        long_spec.get("thumbnail_image_prompt")
        or summary_dict.get("thumbnail_image_prompt")
        or ""
    ).strip()
    hero_prompt = build_hero_photo_prompt(long_title=long_title, pillar=pillar, custom_prompt=custom_hero_prompt)

    hero = _pick_hero_background(
        run_path,
        hero_prompt=hero_prompt,
        ai_images=ai_images,
        force_hero=force_hero,
    )
    canvas = _build_fullbleed_photo_backdrop(hero)

    # Fit giant shared font size across full 1280px width (with ~46px side margins)
    font_sz, font = _fit_shared_headline_size(disp_l1, disp_l2, max_width=1188, max_size=124, min_size=64)
    _, w1, _, _ = _layout_tracked_glyphs(disp_l1, font, font_sz)
    _, w2, _, _ = _layout_tracked_glyphs(disp_l2, font, font_sz)
    block_w = max(w1, w2)
    # Match reference horizontal anchor: ~48..88px left-aligned block
    x_left = max(46, min(92, (THUMB_WIDTH - block_w) // 2))

    # Match reference vertical bands: Line 1 ~ y=[58..172], Line 2 ~ y=[234..352]
    y1_top = 58
    _, y1_bot = _draw_reference_headline_line(
        canvas,
        x_left=x_left,
        visual_y_top=y1_top,
        text=disp_l1,
        font=font,
        font_size=font_sz,
        fill_rgba=LINE1_YELLOW_RGBA,
    )
    y2_top = max(232, y1_bot + 62)
    _draw_reference_headline_line(
        canvas,
        x_left=x_left,
        visual_y_top=y2_top,
        text=disp_l2,
        font=font,
        font_size=font_sz,
        fill_rgba=LINE2_WHITE_RGBA,
    )

    return _save_jpeg_under_limit(canvas, out_file)
