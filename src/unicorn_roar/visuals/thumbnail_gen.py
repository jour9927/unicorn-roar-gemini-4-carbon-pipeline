"""Forensic Reference-Aligned & Anti-Homogenization 16:9 YouTube Thumbnail Generator (1280x720, < 2MB).

Aligned to 24+ authentic `@unicorn-roar` reference thumbnails across multiple visual archetypes:
1. 6 Distinct Documentary Photography Archetypes & Color Grades (with Sibling Anti-Collision):
   - `overhead_macro_fullbleed`: 90-degree top-down flat-lay filling 100% of frame (zero empty blurred wall)
   - `cool_retail_shelf`: Crisp 5800K cool fluorescent Taiwanese supermarket/convenience-store shelf & price tags
   - `wide_taiwan_cityscape`: 24mm f/8 deep-focus aerial/elevated Taiwan skyline, blue sky & green mountains
   - `candid_hands_action`: Mid-action documentary close-up with human hands/utensils pouring, serving, or counting
   - `dark_moody_contrast`: High-contrast dramatic night/industrial/charcoal/power-grid scene (preserves deep shadows)
   - `vivid_street_market`: High-saturation Taiwanese street/wet-market primary colors (red/yellow crates, neon, steel)
2. Dynamic Broadcast Typography Rhythm (NotoSansCJKtc-Black Heavy weight):
   - Scales up to 136px for short 6-8 char direct punches (`薪水比日韓低 / 星巴克比日韓貴`), supports asymmetric
     staircase lines (`中國甲醛白菜 / 意外照出台灣食安問題`) and sarcastic rebuttals (`亂說!`, `答:`, `不!`).
   - Tight reference inter-line spacing (~24% of font size) forming one cohesive title block instead of two
     widely separated dark bands, with archetype/sky-aware vertical placement (`upper`, `mid_upper`, `center_sky`)
     and controlled yellow/white polarity rotation (`#FCF108/#FFFFFF` vs `#FFFFFF/#FCF108`).
3. Clean 3-Pass Layer Style:
   - Subtle localized ambient shadow + tight drop shadow + merged razor-sharp black outer stroke so vivid
     background colors shine right up to the stroke without muddy black soot bars.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageStat

from unicorn_roar.config import (
    REPO_ROOT,
    get_active_brand,
    get_compute_priority,
    get_runtime_endpoint_path,
    is_b850_host,
    resolve_brand_id,
)

THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
MAX_THUMB_BYTES = 1_850_000  # Keep safely under YouTube's 2 MB (2,097,152 bytes) limit

# Forensic RGB measured across authentic reference thumbnails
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


@dataclass(frozen=True)
class CoverArchetype:
    archetype_id: str
    camera_suffix: str
    negative_prompt: str
    color_grade: str
    text_band: str  # "upper" | "mid_upper" | "center_sky"
    crop_y_bias: float


_ANTI_TEXT_NEGATIVE_BASE = (
    "text, letters, chinese characters, numbers, bottle label, jar sticker, "
    "packaging print, license plate, signboard, floor markings, watermark, logo"
)

COVER_ARCHETYPES: dict[str, CoverArchetype] = {
    "overhead_macro_fullbleed": CoverArchetype(
        archetype_id="overhead_macro_fullbleed",
        camera_suffix=(
            ", 90-degree overhead flat-lay macro filling frame edge-to-edge, "
            "cool-white daylight, Nikon Z8 50mm f/5.6, vivid glossy textures, zero empty wall"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, blurry wall, wooden table, "
            "portrait face, cartoon, CGI, illustration, warm sepia, lowres"
        ),
        color_grade="crisp_neutral",
        text_band="mid_upper",
        crop_y_bias=0.50,
    ),
    "cool_retail_shelf": CoverArchetype(
        archetype_id="cool_retail_shelf",
        camera_suffix=(
            ", 35-degree oblique documentary shot under cool-white 6000K fluorescent light, "
            "clean unbranded surfaces, Ricoh GR III 28mm f/4, tack-sharp detail"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, warm wooden table, amber cast, "
            "person, portrait face, cartoon, CGI, 3d render, blurry, lowres"
        ),
        color_grade="cool_fluorescent",
        text_band="upper",
        crop_y_bias=0.54,
    ),
    "wide_taiwan_cityscape": CoverArchetype(
        archetype_id="wide_taiwan_cityscape",
        camera_suffix=(
            ", elevated wide-angle Taiwan panorama under vivid blue sky, white clouds and "
            "green mountains, 24mm f/8 deep focus, crisp documentary clarity"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, flat beige wall, melted containers, "
            "deformed geometry, blurry bokeh, smog, cartoon, CGI, portrait face, lowres"
        ),
        color_grade="skyline_clarity",
        text_band="center_sky",
        crop_y_bias=0.34,
    ),
    "candid_hands_action": CoverArchetype(
        archetype_id="candid_hands_action",
        camera_suffix=(
            ", mid-action documentary close-up in lower two-thirds, dark blurred upper background, "
            "cropped below shoulders, unlabeled plain containers, 35mm f/2.8"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, face, extra fingers, deformed hands, "
            "wooden table, cartoon, CGI, illustration, blurry, lowres"
        ),
        color_grade="candid_natural",
        text_band="upper",
        crop_y_bias=0.58,
    ),
    "dark_moody_contrast": CoverArchetype(
        archetype_id="dark_moody_contrast",
        camera_suffix=(
            ", dramatic dark twilight blue and glowing amber high-contrast documentary photo, "
            "deep shadows, crisp metallic silhouettes, 35mm f/2.8, cinematic clarity"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, bright beige wall, wooden table, "
            "overexposed background, cartoon, CGI, illustration, portrait face, lowres"
        ),
        color_grade="dark_moody",
        text_band="upper",
        crop_y_bias=0.48,
    ),
    "vivid_street_market": CoverArchetype(
        archetype_id="vivid_street_market",
        camera_suffix=(
            ", candid Taiwanese street close-up in lower two-thirds, bold primary color contrast, "
            "dark wet asphalt reflections, 35mm f/4 crisp street focus"
        ),
        negative_prompt=(
            f"{_ANTI_TEXT_NEGATIVE_BASE}, rear vehicle bumper, wooden table, "
            "portrait face, cartoon, CGI, 3d render, blurry, lowres"
        ),
        color_grade="street_vivid",
        text_band="upper",
        crop_y_bias=0.56,
    ),
}

ARCHETYPE_ORDER: tuple[str, ...] = (
    "overhead_macro_fullbleed",
    "cool_retail_shelf",
    "wide_taiwan_cityscape",
    "dark_moody_contrast",
    "candid_hands_action",
    "vivid_street_market",
)

# Multi-variant topic pools: `(keywords, [(subject_key, archetype_id, core_prompt), ...])`
# Every topic cluster provides multiple distinct visual metaphors so sibling episodes NEVER collide.
_TOPIC_SUBJECT_VARIANTS: list[tuple[tuple[str, ...], list[tuple[str, str, str]]]] = [
    (
        ("鐵板麵", "早餐"),
        [
            (
                "iron_plate_noodles_overhead",
                "overhead_macro_fullbleed",
                "Top-down 90-degree full-frame Taiwanese sizzling black-pepper iron-plate noodles with glossy "
                "runny sunny-side-up egg, seared pork chop slices and green scallions on black cast-iron platter "
                "over brushed stainless-steel counter",
            ),
            (
                "breakfast_griddle_hands",
                "candid_hands_action",
                "Taiwanese breakfast shop cook hands in heat gloves flipping golden egg pancake and pork chop "
                "with metal spatulas on steaming flat-top steel griddle",
            ),
        ],
    ),
    (
        ("50嵐", "得正", "手搖", "奶茶", "珍珠", "飲料"),
        [
            (
                "barista_pouring_boba_action",
                "candid_hands_action",
                "Beverage staff hands in black nitrile gloves in lower two-thirds of frame pouring white fresh milk "
                "from sleek unlabeled stainless-steel pitcher into plain clear glass cup of glossy black tapioca "
                "pearls, ice cubes and amber tea on stainless bar",
            ),
            (
                "boba_ice_topdown_grid",
                "overhead_macro_fullbleed",
                "Overhead 90-degree full-frame close-up of colorful unbranded Taiwanese fruit tea, matcha latte and "
                "pearl milk tea cups packed tightly in a bright blue plastic delivery crate with condensation droplets",
            ),
        ],
    ),
    (
        ("外送", "免運", "平臺抽成", "平台抽成"),
        [
            (
                "scooter_delivery_box_rain_night",
                "vivid_street_market",
                "Side-angle street close-up in lower two-thirds of frame looking inside an open bright magenta and "
                "teal insulated thermal delivery cube bag on scooter seat, packed with steaming unbranded Taiwanese "
                "braised-pork bento boxes and sealed soup bowls over wet night asphalt",
            ),
            (
                "takeout_feast_overhead",
                "overhead_macro_fullbleed",
                "Overhead 90-degree flat-lay of opened Taiwanese braised pork bento, crispy fried chicken cutlets "
                "in plain red paper bag, soup bowls and chopsticks filling cool white tile table",
            ),
        ],
    ),
    (
        ("食用容器", "TRITAN", "炸雞盒", "餐盒", "水杯", "容器"),
        [
            (
                "retail_tumblers_cool_aisle",
                "cool_retail_shelf",
                "Taiwanese supermarket housewares shelf in lower two-thirds of frame stocked with colorful unbranded "
                "translucent blue, emerald and clear Tritan water tumblers beside plain red-and-white fried chicken "
                "paper takeout boxes",
            ),
            (
                "food_containers_overhead",
                "overhead_macro_fullbleed",
                "90-degree top-down macro of assorted plain clear Tritan water tumblers, unbranded red paper "
                "fried-chicken boxes and stainless steel bento containers across cool gray stone counter",
            ),
        ],
    ),
    (
        ("國產車", "車價", "關稅", "貨物稅", "汽車"),
        [
            (
                "car_import_port_rows",
                "wide_taiwan_cityscape",
                "Elevated wide-angle harbor dockyard filled with hundreds of gleaming new white, red and blue "
                "sedans and SUVs lined up beside giant ocean car-carrier ship and sapphire-blue sea",
            ),
            (
                "dark_showroom_headlight",
                "dark_moody_contrast",
                "Dramatic dark showroom three-quarter close-up in lower two-thirds of frame showing metallic "
                "deep-blue SUV sculpted hood, unbadged front grille and sharp LED headlights reflecting cyan light strips",
            ),
        ],
    ),
    (
        ("人均GDP", "臺灣病", "台灣病", "匯率", "購買力", "超車日韓"),
        [
            (
                "container_port_export_cranes",
                "wide_taiwan_cityscape",
                "Elevated harbor view of massive crimson-red gantry cranes loading colorful stacked cargo containers "
                "onto large ocean container ship in deep sapphire-blue harbor water against lush green coastal hills",
            ),
            (
                "taipei_financial_dusk_towers",
                "dark_moody_contrast",
                "Dramatic blue-hour twilight panorama of gleaming glass skyscraper towers in Taipei financial "
                "district contrasted against dim low-rise old tin-roof rooftops below",
            ),
        ],
    ),
    (
        ("租客", "房租", "租金", "社宅", "青安", "房價", "租屋"),
        [
            (
                "taipei_skyline_mountains_aerial",
                "wide_taiwan_cityscape",
                "High-angle aerial drone view over Taipei urban skyline with modern high-rise residential towers, "
                "tree-lined avenues, lush emerald mountains and bright blue sky with white clouds",
            ),
            (
                "night_apartment_windows_contrast",
                "dark_moody_contrast",
                "Dramatic twilight blue-hour architectural view of modern glass residential high-rise complex "
                "with warm glowing windows overlooking dark city river and highway light trails",
            ),
            (
                "metal_keys_house_model_cool",
                "cool_retail_shelf",
                "Close-up of brass apartment keyrings, red ink stamp pad and stacks of crisp banknotes on cool "
                "blue-gray marble real-estate desk under bright cool fluorescent light",
            ),
        ],
    ),
    (
        ("臺電", "台電", "電價", "撥補", "煤氣", "天然氣"),
        [
            (
                "high_voltage_pylons_twilight",
                "dark_moody_contrast",
                "Towering steel high-voltage electric transmission pylons and power lines silhouetted against "
                "deep cobalt-blue twilight sky above glowing amber-orange Taiwanese city lights",
            ),
            (
                "industrial_power_substation_aerial",
                "wide_taiwan_cityscape",
                "Elevated wide-angle documentary view of coastal power plant smokestacks, LNG storage domes and "
                "high-voltage switchyard beside deep blue ocean under crisp daylight sky",
            ),
        ],
    ),
    (
        ("缺工", "底薪", "勞工", "勞動", "低薪", "薪資"),
        [
            (
                "empty_steel_kitchen_pass",
                "cool_retail_shelf",
                "Unmanned Taiwanese commercial restaurant brushed stainless-steel service pass counter in lower "
                "two-thirds of frame with silver call bell, neatly folded black chef apron and idle stainless "
                "soup pots, empty dark kitchen stoves behind",
            ),
            (
                "gloved_hands_serving_hotpot_meat",
                "candid_hands_action",
                "Restaurant worker hands in black gloves in lower two-thirds of frame carrying platter of marbled "
                "pink sliced beef beside steaming stainless-steel hotpot broth in busy Taiwanese dining room",
            ),
            (
                "factory_production_line_cool",
                "dark_moody_contrast",
                "High-contrast industrial close-up of automated robotic arms and blue-lit stainless-steel conveyor "
                "line inside modern Taiwanese electronics factory floor",
            ),
        ],
    ),
    (
        ("橄欖油", "調合油", "食用油", "黃豆", "沙拉油"),
        [
            (
                "supermarket_cooking_oil_shelf",
                "cool_retail_shelf",
                "Taiwanese supermarket aisle shelf packed with rows of golden cooking oil plastic bottles and "
                "dark-green glass olive oil bottles with bright yellow shelf price tags under cool white light",
            ),
            (
                "pouring_olive_oil_pan_overhead",
                "overhead_macro_fullbleed",
                "90-degree overhead macro of golden-green extra virgin olive oil pouring into black cast-iron "
                "skillet with fresh garlic cloves and red chili peppers",
            ),
        ],
    ),
]

_PILLAR_SUBJECT_VARIANTS: dict[str, list[tuple[str, str, str]]] = {
    "food_labeling": [
        (
            "supermarket_refrigerated_dairy_aisle",
            "cool_retail_shelf",
            "Taiwanese convenience-store open glass refrigerator shelf stocked with colorful red, green, orange "
            "and blue milk and beverage cartons under crisp cool-white fluorescent lighting",
        ),
        (
            "fresh_bento_ingredients_overhead",
            "overhead_macro_fullbleed",
            "90-degree top-down full-frame Taiwanese bento bowl with glossy glazed fish fillets, bright green "
            "bok choy, braised egg and white rice",
        ),
        (
            "wet_market_crates_vivid",
            "vivid_street_market",
            "Taiwanese traditional market stall with bright red and yellow plastic baskets overflowing with "
            "emerald-green vegetables and fresh seafood on crushed ice",
        ),
    ],
    "consumer_pricing": [
        (
            "self_checkout_kiosks_cool",
            "cool_retail_shelf",
            "Row of modern magenta-red and dark-gray retail self-checkout touchscreen kiosks and shopping baskets "
            "under cool store lighting",
        ),
        (
            "street_food_night_neon",
            "vivid_street_market",
            "Vibrant Taiwanese night market food stall stainless-steel counter with sizzling street snacks, "
            "red plastic stools and glowing cyan-magenta street lights",
        ),
        (
            "cashier_hands_counting_bills",
            "candid_hands_action",
            "Close-up of hands counting crisp red Taiwanese banknotes and coins over stainless-steel checkout tray",
        ),
    ],
    "wage_labor_stats": [
        (
            "empty_steel_kitchen_pass",
            "cool_retail_shelf",
            "Unmanned Taiwanese restaurant stainless-steel service pass counter in lower two-thirds of frame "
            "with silver call bell, folded black chef apron and idle stainless pots, empty kitchen behind",
        ),
        (
            "gloved_hands_serving_hotpot",
            "candid_hands_action",
            "Catering staff hands in black gloves in lower two-thirds of frame plating fresh sliced meat and "
            "hotpot dishes over brushed stainless counter",
        ),
        (
            "office_towers_night_overtime",
            "dark_moody_contrast",
            "Dramatic dark blue twilight view of office building facade with rows of brightly lit overtime windows",
        ),
    ],
    "industry_policy": [
        (
            "harbor_container_cranes_aerial",
            "wide_taiwan_cityscape",
            "Aerial wide-angle view of Taiwanese harbor port with red gantry cranes, colorful stacked shipping "
            "containers and deep blue ocean under clear sky",
        ),
        (
            "power_grid_pylons_twilight",
            "dark_moody_contrast",
            "Steel high-voltage transmission towers against deep blue twilight sky and glowing city lights below",
        ),
        (
            "semiconductor_cleanroom_cool",
            "cool_retail_shelf",
            "Crisp cyan-white high-tech industrial wafer fabrication corridor and metallic precision machinery",
        ),
    ],
    "macro_housing_policy": [
        (
            "taipei_skyline_mountains_aerial",
            "wide_taiwan_cityscape",
            "Elevated aerial panorama of Taipei urban skyline, green mountain ridge and blue sky with clouds",
        ),
        (
            "twilight_towers_river_contrast",
            "dark_moody_contrast",
            "Blue-hour twilight wide shot of glowing residential high-rise towers beside dark river and highway lights",
        ),
        (
            "container_port_export_cranes",
            "wide_taiwan_cityscape",
            "Aerial view of Taiwanese container port with red and green cranes, stacked cargo ships and blue sea",
        ),
    ],
}

_LEGACY_HOMOGENEOUS_MARKERS = (
    "lower-half close-up",
    "lower 55 percent",
    "lower half of the frame",
    "wooden counter",
    "wooden dining table",
    "wood counter",
    "wheel-cake",
    "concrete apartment buildings",
)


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
    """Format headline text to match @unicorn-roar cover style (half-width ?/!/:, space pauses, Taiwan terms)."""
    s = re.sub(r"#[^\s#]+", "", str(text or "")).strip()
    for src_w, dst_w in (
        ("臺灣", "台灣"),
        ("臺電", "台電"),
        ("臺北", "台北"),
        ("平臺", "平台"),
    ):
        s = s.replace(src_w, dst_w)
    s = s.replace("？", "?").replace("！", "!").replace("％", "%").replace("：", ":")
    # Keep dialogue colon `答:` / `問:` intact while turning commas/semicolons into compact spaces
    s = re.sub(r"[，、；;｜|]+", " ", s)
    s = re.sub(r"[「」『』《》【】]", "", s)
    s = re.sub(r"\s*([?!:])\s*", r"\1 ", s).strip()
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
    """Distill episode title & hooks into reference-style 2-line cover copy."""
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
        m_end = re.search(r"^(.*[？！?!])[^？！?!]{1,14}$", clean_title)
        if m_end:
            clean_title = m_end.group(1)
        clauses = [c.strip() for c in re.split(r"[？！?!，、；;｜|]", clean_title) if len(c.strip()) >= 5]
        if not l1:
            l1 = _clean_hook_line(clauses[0] if clauses else clean_title, max_chars=10.5)
            if l1 and l1[-1] not in "？！?!":
                l1 += "？"
        if not l2:
            src2 = clauses[1] if len(clauses) > 1 else (clean_title[len(l1) :] or "真相全拆解")
            l2 = _clean_hook_line(src2, max_chars=11.0)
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


def _scan_sibling_cover_history(run_dir: Path) -> list[dict[str, Any]]:
    """Read sibling `output/thumbnail_meta.json` records (excluding `run_dir`) sorted oldest -> newest."""
    parent = run_dir.parent
    if not parent.is_dir():
        return []
    records: list[tuple[float, str, dict[str, Any]]] = []
    for child in sorted(parent.iterdir()):
        if not child.is_dir() or child.resolve() == run_dir.resolve():
            continue
        meta_p = child / "output" / "thumbnail_meta.json"
        if not meta_p.is_file():
            continue
        try:
            data = json.loads(meta_p.read_text(encoding="utf-8"))
            mtime = meta_p.stat().st_mtime
            records.append((mtime, child.name, data))
        except Exception:
            continue
    records.sort(key=lambda t: (t[0], t[1]))
    return [r[2] for r in records]


def _is_legacy_homogeneous_prompt(prompt: str) -> bool:
    low = (prompt or "").lower()
    if not low:
        return False
    hits = sum(1 for m in _LEGACY_HOMOGENEOUS_MARKERS if m in low)
    if hits >= 2 or "wheel-cake" in low:
        return True
    # Guard against semantic concept bleeding (e.g. mixing prep bowls + coins into bowls of coins)
    if "bowls" in low and "coins" in low:
        return True
    return False


def _trim_prompt_clauses(prompt: str, max_words: int = 31) -> str:
    """Trim core prompt cleanly on comma/clause boundaries without dropping main subject nouns."""
    cleaned = re.sub(r"\s+", " ", (prompt or "").strip()).rstrip(",. ")
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    clauses = [c.strip() for c in cleaned.split(",") if c.strip()]
    kept: list[str] = []
    count = 0
    for cl in clauses:
        cl_words = cl.split()
        if count + len(cl_words) <= max_words:
            kept.append(cl)
            count += len(cl_words)
        else:
            # If we have fewer than 20 words so far (e.g. comma inside adjective list), fill up to max_words
            if count < 20:
                rem = max_words - count
                kept.append(" ".join(cl_words[:rem]))
            break
    return ", ".join(kept)


def select_episode_cover_plan(
    run_dir: Path | None,
    *,
    long_title: str,
    pillar: str = "",
    custom_prompt: str = "",
    preferred_style: str = "",
    preferred_polarity: str = "",
) -> dict[str, Any]:
    """Select an anti-colliding `(archetype, subject_key, prompt, negative_prompt, color_polarity)` plan."""
    history = _scan_sibling_cover_history(run_dir) if run_dir is not None else []
    recent_archetypes = [str(h.get("archetype") or "") for h in history[-3:] if h.get("archetype")]
    used_subjects = {str(h.get("subject_key") or "") for h in history[-8:] if h.get("subject_key")}
    recent_polarities = [str(h.get("color_polarity") or "yellow_top") for h in history[-2:]]

    haystack = long_title or ""
    matched_variants: list[tuple[str, str, str]] = []
    for keywords, variants in _TOPIC_SUBJECT_VARIANTS:
        if any(kw in haystack for kw in keywords):
            matched_variants.extend(variants)

    pillar_pool = _PILLAR_SUBJECT_VARIANTS.get(pillar, _PILLAR_SUBJECT_VARIANTS["consumer_pricing"])
    for pv in pillar_pool:
        if pv not in matched_variants:
            matched_variants.append(pv)

    ep_key = f"{run_dir.name if run_dir else ''}:{long_title}:{pillar}"
    ep_hash = int(hashlib.sha256(ep_key.encode("utf-8")).hexdigest()[:8], 16)

    # Honour explicit valid `preferred_style` when provided
    explicit_arch = preferred_style.strip() if preferred_style.strip() in COVER_ARCHETYPES else ""

    best_variant: tuple[str, str, str] | None = None
    best_rank = -10_000
    for idx, (subj_key, arch_id, core_prompt) in enumerate(matched_variants):
        score = 0
        if explicit_arch and arch_id == explicit_arch:
            score += 120
        # Strongly penalize repeating subjects or recent archetypes
        if subj_key in used_subjects:
            score -= 90
        if recent_archetypes and arch_id == recent_archetypes[-1]:
            score -= 75
        elif arch_id in recent_archetypes:
            score -= 40
        # Slight topic-match priority for earlier (topic-specific) entries, broken deterministically by hash
        if idx < 2:
            score += 18
        score += ((ep_hash + idx * 7) % 13)
        if score > best_rank:
            best_rank = score
            best_variant = (subj_key, arch_id, core_prompt)

    assert best_variant is not None
    subj_key, chosen_arch_id, variant_core_prompt = best_variant
    if explicit_arch:
        chosen_arch_id = explicit_arch
    arch = COVER_ARCHETYPES[chosen_arch_id]

    use_custom = bool(
        custom_prompt
        and len(custom_prompt.strip()) >= 20
        and not _is_legacy_homogeneous_prompt(custom_prompt)
    )
    if use_custom:
        base = _trim_prompt_clauses(custom_prompt, max_words=31)
        final_prompt = base + arch.camera_suffix
        if not explicit_arch:
            subj_key = f"custom_{hashlib.sha256(base.encode('utf-8')).hexdigest()[:8]}"
    else:
        base_variant = _trim_prompt_clauses(variant_core_prompt, max_words=31)
        final_prompt = base_variant + arch.camera_suffix

    if preferred_polarity in ("yellow_top", "white_top"):
        polarity = preferred_polarity
    else:
        # Authentic ~25% white-top / yellow-bottom rotation (like ref_101), never two white_top in a row
        if "white_top" in recent_polarities:
            polarity = "yellow_top"
        elif len(recent_polarities) >= 2 and all(p == "yellow_top" for p in recent_polarities):
            polarity = "white_top"
        else:
            polarity = "white_top" if (ep_hash % 4 == 3) else "yellow_top"

    return {
        "archetype": arch.archetype_id,
        "subject_key": subj_key,
        "prompt": final_prompt,
        "negative_prompt": arch.negative_prompt,
        "color_grade": arch.color_grade,
        "text_band": arch.text_band,
        "crop_y_bias": arch.crop_y_bias,
        "color_polarity": polarity,
    }


def build_hero_photo_prompt(
    long_title: str,
    pillar: str = "",
    custom_prompt: str = "",
    *,
    run_dir: Path | None = None,
    preferred_style: str = "",
) -> str:
    """Build a concise (<68 CLIP tokens) archetype-diverse documentary cover prompt."""
    plan = select_episode_cover_plan(
        run_dir,
        long_title=long_title,
        pillar=pillar,
        custom_prompt=custom_prompt,
        preferred_style=preferred_style,
    )
    return str(plan["prompt"])


def build_thumb_hero_sdxl_spec(blueprint: Any, run_dir: Path) -> dict[str, Any]:
    """Build a deterministic 1344x768 RealVisXL V5.0 request spec for Phase 5 batch image generation."""
    bp_dict = blueprint.model_dump() if hasattr(blueprint, "model_dump") else dict(blueprint)
    long_spec = bp_dict.get("long_video") or {}
    long_title = str(long_spec.get("title") or bp_dict.get("topic") or run_dir.name)
    pillar = str(bp_dict.get("pillar") or "")
    plan = select_episode_cover_plan(
        run_dir.resolve(),
        long_title=long_title,
        pillar=pillar,
        custom_prompt=str(long_spec.get("thumbnail_image_prompt") or "").strip(),
        preferred_style=str(long_spec.get("thumbnail_style") or "").strip(),
        preferred_polarity=str(long_spec.get("thumbnail_color_polarity") or "").strip(),
    )
    prompt = str(plan["prompt"])
    seed = int(hashlib.sha256(f"{run_dir.name}:{prompt}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    return {
        "id": "thumb_hero",
        "prompt": prompt,
        "negative_prompt": str(plan["negative_prompt"]),
        "width": 1344,
        "height": 768,
        "seed": seed,
    }


def _generate_dedicated_hero_on_b850(
    run_dir: Path,
    prompt: str,
    *,
    negative_prompt: str = "",
    force: bool = False,
) -> Path | None:
    """Render a dedicated 1344x768 RealVisXL V5.0 hero background photo (B850M CUDA primary, Colab RTX6000 fallback)."""
    vis_dir = run_dir / "visuals"
    hero_png = vis_dir / "thumb_hero.png"
    if hero_png.is_file() and hero_png.stat().st_size > 25_000 and not force:
        return hero_png

    if str(run_dir).startswith("/tmp/") and not force:
        return None

    priority = get_compute_priority()
    vis_dir.mkdir(parents=True, exist_ok=True)
    req_file = run_dir / "temp" / "thumb_hero_req.json"
    req_file.parent.mkdir(parents=True, exist_ok=True)
    seed = int(hashlib.sha256(f"{run_dir.name}:{prompt}".encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    img_spec: dict[str, Any] = {
        "id": "thumb_hero",
        "prompt": prompt,
        "width": 1344,
        "height": 768,
        "seed": seed,
    }
    if negative_prompt:
        img_spec["negative_prompt"] = negative_prompt

    req_file.write_text(
        json.dumps({"images": [img_spec]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    try:
        # Priority 1: B850M local CUDA RealVisXL V5.0
        if is_b850_host() and priority in ("b850_first", "local_only"):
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

            if free_gib >= 2.2:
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
                    if hero_png.is_file() and hero_png.stat().st_size > 25_000:
                        return hero_png
                except Exception as exc:
                    print(f"[WARN] B850M local thumbnail hero render failed ({exc}); checking fallback.", file=sys.stderr)

        # Priority 2: Secondary Colab RTX PRO 6000 worker when configured
        if priority != "local_only" and not str(run_dir).startswith("/tmp/"):
            from unicorn_roar.remote.rtx6000_client import (
                RTX6000WorkerClient,
                RemoteWorkerEndpoint,
            )

            ep = RemoteWorkerEndpoint.from_file(get_runtime_endpoint_path())
            if ep is not None:
                try:
                    client = RTX6000WorkerClient(ep)
                    remote_job_dir = f"runs/{run_dir.name}/thumb_hero"
                    client.upload_file(REPO_ROOT / "scripts/rtx6000_gpu_engine.py", "scripts/rtx6000_gpu_engine.py")
                    client.upload_file(req_file, f"{remote_job_dir}/thumb_hero_req.json")
                    jid = client.submit_job(
                        f".venv/bin/python scripts/rtx6000_gpu_engine.py --task generate_images "
                        f"--req {remote_job_dir}/thumb_hero_req.json --out {remote_job_dir}/out",
                        job_id=f"thumb_hero_{run_dir.name}",
                    )
                    info = client.wait_job(jid, poll_interval=3.0, timeout=420.0)
                    if info.get("rc") == 0:
                        client.download_file(f"{remote_job_dir}/out/thumb_hero.png", hero_png)
                    client.exec_sync(f"rm -rf {remote_job_dir}")
                except Exception as exc:
                    print(f"[WARN] Remote RTX6000 thumbnail hero fallback skipped ({exc})", file=sys.stderr)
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
    negative_prompt: str = "",
    ai_images: dict[str, Path] | None = None,
    force_hero: bool = False,
) -> Image.Image | None:
    """Prioritize dedicated `visuals/thumb_hero.png`, then episode AI visuals, then Long MP4 frame."""
    dedicated = _generate_dedicated_hero_on_b850(
        run_dir,
        hero_prompt,
        negative_prompt=negative_prompt,
        force=force_hero,
    )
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


def _apply_channel_multipliers(img: Image.Image, r_mul: float, g_mul: float, b_mul: float) -> Image.Image:
    r, g, b = img.split()
    r = r.point(lambda v: max(0, min(255, int(round(v * r_mul)))))
    g = g.point(lambda v: max(0, min(255, int(round(v * g_mul)))))
    b = b.point(lambda v: max(0, min(255, int(round(v * b_mul)))))
    return Image.merge("RGB", (r, g, b))


def _build_fullbleed_photo_backdrop(
    hero_img: Image.Image | None,
    *,
    color_grade: str = "crisp_neutral",
    crop_y_bias: float = 0.52,
) -> Image.Image:
    """Compose a 1280x720 full-bleed photograph with distinct archetype-specific color grading."""
    W, H = THUMB_WIDTH, THUMB_HEIGHT
    if hero_img is None:
        return Image.new("RGBA", (W, H), (34, 38, 46, 255))

    src = hero_img.convert("RGB")
    st = ImageStat.Stat(src.resize((160, 90), Image.Resampling.BILINEAR))
    lum = 0.299 * st.mean[0] + 0.587 * st.mean[1] + 0.114 * st.mean[2]

    if color_grade == "dark_moody":
        # Preserve intentional dramatic night/industrial dark contrast (only rescue pitch-black < 46)
        if lum < 46.0:
            src = ImageEnhance.Brightness(src).enhance(min(1.22, 54.0 / max(lum, 20.0)))
        elif lum > 135.0:
            src = ImageEnhance.Brightness(src).enhance(0.86)
        src = _apply_channel_multipliers(src, 0.94, 0.98, 1.08)
        src = ImageEnhance.Contrast(src).enhance(1.16)
        src = ImageEnhance.Color(src).enhance(1.12)
    elif color_grade == "cool_fluorescent":
        if lum < 88.0:
            src = ImageEnhance.Brightness(src).enhance(min(1.22, 102.0 / max(lum, 35.0)))
        src = _apply_channel_multipliers(src, 0.93, 1.00, 1.08)
        src = ImageEnhance.Contrast(src).enhance(1.09)
        src = ImageEnhance.Color(src).enhance(1.12)
    elif color_grade == "skyline_clarity":
        if lum < 92.0:
            src = ImageEnhance.Brightness(src).enhance(min(1.20, 106.0 / max(lum, 35.0)))
        src = _apply_channel_multipliers(src, 0.96, 1.01, 1.06)
        src = ImageEnhance.Contrast(src).enhance(1.10)
        src = ImageEnhance.Color(src).enhance(1.15)
    elif color_grade == "street_vivid":
        if lum < 72.0:
            src = ImageEnhance.Brightness(src).enhance(min(1.18, 86.0 / max(lum, 30.0)))
        src = _apply_channel_multipliers(src, 0.98, 1.00, 1.04)
        src = ImageEnhance.Contrast(src).enhance(1.13)
        src = ImageEnhance.Color(src).enhance(1.18)
    else:
        # crisp_neutral / candid_natural — remove yellow-amber cast while keeping food/hands appetizing
        if lum < 86.0:
            src = ImageEnhance.Brightness(src).enhance(min(1.22, 102.0 / max(lum, 35.0)))
        src = _apply_channel_multipliers(src, 0.98, 1.00, 1.03)
        src = ImageEnhance.Contrast(src).enhance(1.08)
        src = ImageEnhance.Color(src).enhance(1.10)

    src = ImageEnhance.Sharpness(src).enhance(1.12)

    scale = max(W / src.width, H / src.height)
    nw = int(math.ceil(src.width * scale))
    nh = int(math.ceil(src.height * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = max(0, (nw - W) // 2)
    bias = max(0.0, min(1.0, float(crop_y_bias)))
    y0 = max(0, int((nh - H) * bias))
    return resized.crop((x0, y0, x0 + W, y0 + H)).convert("RGBA")


def _char_tracking(ch: str, next_ch: str | None, font_size: int) -> int:
    """Tight Premiere/Photoshop broadcast tracking (-3 to -5px CJK, compact half-width spaces/punct)."""
    if ch == " ":
        return -int(round(font_size * 0.08))
    if ch in "?!:":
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
    max_width: int = 1192,
    max_size: int = 136,
    min_size: int = 66,
) -> tuple[int, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Choose a commanding unified font size (up to 136px for short 6-8 char hooks)."""
    for sz in range(max_size, min_size - 1, -2):
        font = _load_tc_black_font(sz)
        _, w1, _, _ = _layout_tracked_glyphs(line1, font, sz)
        _, w2, _, _ = _layout_tracked_glyphs(line2, font, sz)
        if max(w1, w2) <= max_width:
            return sz, font
    return min_size, _load_tc_black_font(min_size)


def _resolve_vertical_anchor(
    canvas: Image.Image,
    text_band: str,
    font_size: int,
) -> int:
    """Choose top Y coordinate (`upper`, `mid_upper`, or `center_sky` exposing upper sky/landmarks)."""
    if text_band == "center_sky":
        rgb = canvas.convert("RGB")
        top_strip = rgb.crop((0, 0, THUMB_WIDTH, int(THUMB_HEIGHT * 0.20)))
        mid_strip = rgb.crop((0, int(THUMB_HEIGHT * 0.20), THUMB_WIDTH, int(THUMB_HEIGHT * 0.38)))
        st_top = ImageStat.Stat(top_strip)
        st_mid = ImageStat.Stat(mid_strip)
        top_lum = 0.299 * st_top.mean[0] + 0.587 * st_top.mean[1] + 0.114 * st_top.mean[2]
        mid_lum = 0.299 * st_mid.mean[0] + 0.587 * st_mid.mean[1] + 0.114 * st_mid.mean[2]
        has_open_top_sky = top_lum >= 95.0 or st_top.mean[2] > st_top.mean[0] + 6.0
        if has_open_top_sky and mid_lum >= 112.0:
            # Deep open sky down to ~38% (e.g. Taipei skyline) -> anchor at ~116-132px like ref_31
            return 132 if font_size <= 118 else 116
        if has_open_top_sky:
            # High horizon (e.g. harbor ship/cranes starting around 20-25%) -> lift text so hero isn't covered
            return 84 if font_size <= 118 else 72
        return 68
    if text_band == "mid_upper":
        return 84 if font_size <= 122 else 72
    return 52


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
    """Render one headline line with crisp merged black stroke + subtle non-muddy localized cushion."""
    positions, total_w, min_top, max_bot = _layout_tracked_glyphs(text, font, font_size)
    draw_y = visual_y_top - min_top
    glyph_h = max_bot - min_top

    stroke_w = max(8, int(round(font_size * 0.085)))
    halo_stroke = max(14, int(round(font_size * 0.155)))
    halo_blur = max(11, int(round(font_size * 0.135)))

    # Pass 1A: Clean localized soft ambient cushion (lets background colors breathe between lines!)
    halo_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(halo_layer)
    for ch, dx in positions:
        if ch == " ":
            continue
        hdraw.text(
            (x_left + dx, draw_y + 2),
            ch,
            font=font,
            fill=(0, 0, 0, 162),
            stroke_width=halo_stroke,
            stroke_fill=(0, 0, 0, 162),
        )
    halo_layer = halo_layer.filter(ImageFilter.GaussianBlur(radius=halo_blur))
    canvas.alpha_composite(halo_layer)

    # Pass 1B: Tight crisp drop shadow for edge separation over bright highlights
    tight_shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    tsdraw = ImageDraw.Draw(tight_shadow)
    for ch, dx in positions:
        if ch == " ":
            continue
        tsdraw.text(
            (x_left + dx + 2, draw_y + 4),
            ch,
            font=font,
            fill=(0, 0, 0, 205),
            stroke_width=stroke_w + 3,
            stroke_fill=(0, 0, 0, 205),
        )
    tight_shadow = tight_shadow.filter(ImageFilter.GaussianBlur(radius=4))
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
    """Generate a 1280x720 YouTube cover JPEG with multi-archetype diversity & reference typography."""
    run_path = Path(run_dir).resolve()
    out_file = output_path or (run_path / "output" / "long_thumbnail_1280x720.jpg")
    if out_file.is_file() and out_file.stat().st_size > 15_000 and not force and not force_hero:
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
    preferred_style = str(
        long_spec.get("thumbnail_style")
        or summary_dict.get("thumbnail_style")
        or ""
    ).strip()
    preferred_polarity = str(
        long_spec.get("thumbnail_color_polarity")
        or summary_dict.get("thumbnail_color_polarity")
        or ""
    ).strip()

    plan = select_episode_cover_plan(
        run_path,
        long_title=long_title,
        pillar=pillar,
        custom_prompt=custom_hero_prompt,
        preferred_style=preferred_style,
        preferred_polarity=preferred_polarity,
    )

    hero = _pick_hero_background(
        run_path,
        hero_prompt=str(plan["prompt"]),
        negative_prompt=str(plan["negative_prompt"]),
        ai_images=ai_images,
        force_hero=force_hero,
    )
    canvas = _build_fullbleed_photo_backdrop(
        hero,
        color_grade=str(plan["color_grade"]),
        crop_y_bias=float(plan["crop_y_bias"]),
    )

    font_sz, font = _fit_shared_headline_size(disp_l1, disp_l2, max_width=1192, max_size=136, min_size=66)
    _, w1, _, _ = _layout_tracked_glyphs(disp_l1, font, font_sz)
    _, w2, _, _ = _layout_tracked_glyphs(disp_l2, font, font_sz)
    block_w = max(w1, w2)
    x_left = max(44, min(96, (THUMB_WIDTH - block_w) // 2))

    y1_top = _resolve_vertical_anchor(canvas, str(plan["text_band"]), font_sz)
    if plan["color_polarity"] == "white_top":
        c_line1, c_line2 = LINE2_WHITE_RGBA, LINE1_YELLOW_RGBA
    else:
        c_line1, c_line2 = LINE1_YELLOW_RGBA, LINE2_WHITE_RGBA

    _, y1_bot = _draw_reference_headline_line(
        canvas,
        x_left=x_left,
        visual_y_top=y1_top,
        text=disp_l1,
        font=font,
        font_size=font_sz,
        fill_rgba=c_line1,
    )
    # Tight reference inter-line gap (~25% of font size) so both lines read as one cohesive headline block
    line_gap = max(20, int(round(font_sz * 0.25)))
    y2_top = y1_bot + line_gap
    _draw_reference_headline_line(
        canvas,
        x_left=x_left,
        visual_y_top=y2_top,
        text=disp_l2,
        font=font,
        font_size=font_sz,
        fill_rgba=c_line2,
    )

    saved = _save_jpeg_under_limit(canvas, out_file)

    # Persist lightweight cover metadata so subsequent runs automatically avoid style/subject collisions
    meta_file = out_file.parent / "thumbnail_meta.json"
    try:
        meta_file.write_text(
            json.dumps(
                {
                    "run_id": run_path.name,
                    "pillar": pillar,
                    "archetype": plan["archetype"],
                    "subject_key": plan["subject_key"],
                    "color_grade": plan["color_grade"],
                    "text_band": plan["text_band"],
                    "color_polarity": plan["color_polarity"],
                    "font_size": font_sz,
                    "y1_top": y1_top,
                    "y2_top": y2_top,
                    "line1": disp_l1,
                    "line2": disp_l2,
                    "hero_prompt": plan["prompt"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass

    return saved
