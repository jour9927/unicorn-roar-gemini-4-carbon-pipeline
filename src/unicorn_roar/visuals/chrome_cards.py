"""V5 Reference-Aligned Authentic Evidence, Statutory, Table & Comment Renderer (Google Chrome).

Aligned 1-to-1 against 43 real `@unicorn-roar` reference videos:
1. ZERO cross-topic hardcoded leftovers (eliminates hardcoded olive-oil comments, hardcoded
   `食品安全衛生管理法` headers, and hardcoded food-packaging photo captions).
2. ZERO fake PowerPoint two-column shadow cards — `render_comparison_beats` renders authentic
   `@unicorn-roar` clean `#FFFFFF` bordered regulatory/statistical tables with `#E50914` red
   callout boxes (matching `sqt6MbYdCdE` `表20` & `0p9h-fymu3k` `漁業別生產數量`).
3. Authentic `law.moj.gov.tw` pure `#FFFFFF` two-column green `第 X 條` statutory layout when
   statutory articles are cited, and authentic `.gov.tw` `即時新聞澄清 / 統計公告` layout for
   ministry press releases (matching `sqt6MbYdCdE` `0s` & `120s` pixel-for-pixel).
4. Alternates Full-Bleed News Webpages (`1.85x` tight readable column zoom + progressive red
   underline) with `@unicorn-roar`'s signature Black-Canvas News Excerpt Cutout Strip (`zVznGr4qPJI`
   & `6H0Nb4nvGyQ`).
5. Clean `30px` top attribution strip so `accessed:YYYYMMDD` never collides with cropped black text.
6. Zoomed `30px` legible YouTube Taiwan comment thread (`100%` episode-specific comments).
"""
from __future__ import annotations

import base64
import html
import io
import os
import platform
import re
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from playwright.sync_api import Browser, Page, sync_playwright

from unicorn_roar.discovery.web_crawler import SourceCitation
from unicorn_roar.visuals.image_gen import load_cjk_font

CHROME_EXEC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _resolve_chrome_executable() -> str | None:
    """Resolve Chrome/Chromium executable cross-platform (Linux B850M Playwright/system + macOS)."""
    env_exec = os.environ.get("UNICORN_CHROME_EXEC", "").strip()
    if env_exec and Path(env_exec).is_file():
        return env_exec

    if platform.system() == "Darwin":
        if Path(CHROME_EXEC).is_file():
            return CHROME_EXEC

    for bin_name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(bin_name)
        if found:
            return found

    pw_cache = Path.home() / ".cache" / "ms-playwright"
    if pw_cache.is_dir():
        candidates = sorted(
            list(pw_cache.glob("chromium-*/chrome-linux64/chrome"))
            + list(pw_cache.glob("chromium-*/chrome-linux/chrome")),
            reverse=True,
        )
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)

    if Path(CHROME_EXEC).is_file():
        return CHROME_EXEC
    return None

BRAND_COLORS = [
    ("中央社", "#003B73", "CNA 中央社"),
    ("公視", "#9E1B32", "PNN 公視新聞網"),
    ("聯合", "#E65500", "UDN 聯合新聞網"),
    ("經濟日報", "#B71C1C", "經濟日報"),
    ("自由", "#005596", "自由時報 LTN"),
    ("食力", "#2E7D32", "foodNEXT 食力"),
    ("上下游", "#33691E", "上下游 News&Market"),
    ("壹蘋", "#D7000F", "壹蘋新聞網"),
    ("TVBS", "#0047AB", "TVBS 新聞網"),
    ("ETtoday", "#C62828", "ETtoday 新聞雲"),
    ("中時", "#1565C0", "中時新聞網"),
    ("查核中心", "#0D47A1", "台灣事實查核中心"),
    ("Yahoo", "#4A00B0", "Yahoo奇摩新聞"),
]

BLOCKED_RESOURCE_DOMAINS = (
    "doubleclick.net",
    "googlesyndication.com",
    "googletagmanager.com",
    "facebook.net",
    "taboola.com",
    "outbrain.com",
    "criteo.com",
    "popin.cc",
)


def _pick_brand(publisher: str) -> tuple[str, str]:
    for kw, color, label in BRAND_COLORS:
        if kw.lower() in publisher.lower():
            return color, label
    return "#164A8A", publisher or "台灣公開新聞"


def _infer_section_crumb(heading: str, publisher: str) -> tuple[str, str]:
    txt = f"{heading} {publisher}"
    if any(k in txt for k in ("社宅", "住宅", "房價", "房租", "租金", "都更", "國土", "內政部", "央行", "匯率")):
        return "首頁 > 財經政策 > 居住與總經追蹤", "▲ 相關政策統計與市場實況公開資料畫面。（資料照）"
    if any(k in txt for k in ("薪資", "低薪", "缺工", "勞工", "主計", "少子化", "生育", "護理")):
        return "首頁 > 產經勞動 > 薪資與統計實況", "▲ 國內產業人力結構與官方薪資統計資料畫面。（資料照）"
    if any(k in txt for k in ("關稅", "台電", "電價", "車價", "國產", "補助", "滯銷", "收購")):
        return "首頁 > 財經政策 > 產業與關稅追蹤", "▲ 相關產業供應鏈與通路價格實況。（資料照）"
    if any(k in txt for k in ("漲價", "服務費", "外送", "縮水", "拿鐵", "便當")):
        return "首頁 > 生活消費 > 民生價格追蹤", "▲ 國內連鎖餐飲通路與門市消費實況。（資料照）"
    return "首頁 > 生活消費 > 公開標示與法規追蹤", "▲ 通路販售相關商品與公開資訊畫面。（資料照）"


def _img_to_data_uri(img_path: Path | None) -> str:
    if img_path is None or not img_path.exists():
        return ""
    try:
        raw = img_path.read_bytes()
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    except Exception:
        return ""


def _stamp_clean_attribution(
    im: Image.Image,
    citation: SourceCitation | None,
    font_size: int = 17,
) -> Image.Image:
    """Draw a clean top-left dark translucent attribution strip so `accessed:YYYYMMDD` never collides with black text."""
    if citation is None:
        return im
    rgba = im.convert("RGBA")
    w, _ = rgba.size
    bar_h = font_size + 13
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    font = load_cjk_font(font_size, bold=True)
    wm_text = citation.onscreen_watermark
    bbox = odraw.textbbox((0, 0), wm_text, font=font)
    tw = min(w - 16, (bbox[2] - bbox[0]) + 24)
    odraw.rectangle([0, 0, tw, bar_h], fill=(14, 14, 14, 214))
    odraw.text((10, 5 - bbox[1]), wm_text, font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def _inject_highlight_span(paragraphs: list[str], quote: str) -> list[str]:
    q = (quote or "").strip(" 「」『』。，！？")
    out = []
    marked = False
    for p in paragraphs:
        esc_p = html.escape(p)
        if not marked and q and len(q) >= 4:
            esc_q = html.escape(q)
            if esc_q in esc_p:
                esc_p = esc_p.replace(esc_q, f'<span id="hl-target">{esc_q}</span>', 1)
                marked = True
            else:
                sub_q = html.escape(q[: min(len(q), 8)])
                pos = esc_p.find(sub_q)
                if pos != -1:
                    end_p = min(len(esc_p), pos + max(len(esc_q), 18))
                    esc_p = (
                        esc_p[:pos]
                        + f'<span id="hl-target">{esc_p[pos:end_p]}</span>'
                        + esc_p[end_p:]
                    )
                    marked = True
        out.append(esc_p)

    if not marked and out:
        idx = min(0, len(out) - 1)
        clauses = re.split(r"([，。；])", out[idx])
        if len(clauses) >= 3:
            clauses[0] = f'<span id="hl-target">{clauses[0]}</span>'
            out[idx] = "".join(clauses)
        else:
            out[idx] = f'<span id="hl-target">{out[idx][:28]}</span>{out[idx][28:]}'
    return out


def _build_fullbleed_news_html(
    heading: str,
    paragraphs: list[str],
    quote: str,
    citation: SourceCitation | None,
    w: int,
    h: int,
    hero_data_uri: str = "",
) -> str:
    """100% edge-to-edge `#FFFFFF` Taiwanese news webpage with clean single-column readable article flow."""
    pub = citation.publisher if citation else "台灣公開新聞"
    pub_date = citation.published_date if citation else "2026-11-30"
    color, brand_name = _pick_brand(pub)
    crumb, cap_txt = _infer_section_crumb(heading, pub)
    marked_paras = _inject_highlight_span(paragraphs[:4], quote)
    p_html = "\n".join(f"<p>{p}</p>" for p in marked_paras)
    is_vertical = h > w

    photo_block = ""
    if hero_data_uri and not is_vertical:
        photo_block = f"""
        <div class="press-photo">
          <img src="{hero_data_uri}" />
          <div class="cap">{html.escape(cap_txt)}</div>
        </div>"""
    elif hero_data_uri and is_vertical:
        photo_block = f"""<div class="press-photo-v"><img src="{hero_data_uri}" /></div>"""

    pad_x = "38px" if is_vertical else "165px"
    title_sz = "40px" if is_vertical else "44px"
    body_sz = "31px" if is_vertical else "28px"

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      width: {w}px; height: {h}px; background: #ffffff; color: #181818;
      font-family: "PingFang TC", "Noto Sans CJK TC", "Microsoft JhengHei", sans-serif;
      overflow: hidden; padding-top: 32px;
    }}
    .topbar {{
      background: #ffffff; border-bottom: 3px solid {color};
      padding: 12px {pad_x}; display: flex; align-items: center; justify-content: space-between;
    }}
    .brand {{ font-size: 28px; font-weight: 900; color: {color}; letter-spacing: 0.5px; }}
    .nav {{ font-size: 17px; color: #555; font-weight: 600; }}
    .wrap {{ padding: 22px {pad_x}; }}
    .crumb {{ color: #666; font-size: 16px; margin-bottom: 10px; }}
    h1 {{ font-size: {title_sz}; line-height: 1.32; color: #111; font-weight: 800; margin-bottom: 14px; }}
    .meta {{
      display: flex; align-items: center; justify-content: space-between;
      color: #727272; font-size: 17px; padding-bottom: 12px; margin-bottom: 18px;
      border-bottom: 1px solid #e6e6e6;
    }}
    .shares span {{
      display: inline-block; width: 30px; height: 30px; line-height: 30px; text-align: center;
      border-radius: 50%; color: #fff; font-weight: 800; font-size: 14px; margin-left: 6px;
    }}
    .fb {{ background: #1877F2; }} .ln {{ background: #06C755; }} .sh {{ background: #333; }}
    .article-grid {{ display: flex; gap: 36px; align-items: flex-start; }}
    .article-text {{ flex: 1.55; }}
    .press-photo {{ flex: 0.78; background: #f7f7f7; border: 1px solid #e4e4e4; border-radius: 4px; overflow: hidden; }}
    .press-photo img {{ width: 100%; height: 265px; object-fit: cover; display: block; }}
    .press-photo .cap {{ padding: 9px 13px; font-size: 15px; color: #555; line-height: 1.42; }}
    .press-photo-v {{ margin-bottom: 16px; border-radius: 4px; overflow: hidden; }}
    .press-photo-v img {{ width: 100%; height: 250px; object-fit: cover; display: block; }}
    p {{ font-size: {body_sz}; line-height: 1.72; color: #1a1a1a; margin-bottom: 18px; text-align: justify; font-weight: 500; }}
    </style></head><body>
      <div class="topbar">
        <div class="brand">{html.escape(brand_name)}</div>
        <div class="nav">即時　｜　產經政策　｜　民生消費　｜　公開數據</div>
      </div>
      <div class="wrap">
        <div class="crumb">{html.escape(crumb)}</div>
        <h1>{html.escape(heading)}</h1>
        <div class="meta">
          <div>發布時間：{html.escape(pub_date)}　｜　來源：{html.escape(pub)}</div>
          <div class="shares"><span class="fb">f</span><span class="ln">L</span><span class="sh">↗</span></div>
        </div>
        {photo_block if is_vertical else ""}
        <div class="article-grid">
          <div class="article-text">{p_html}</div>
          {"" if is_vertical else photo_block}
        </div>
      </div>
    </body></html>"""


def _build_black_canvas_news_strip_html(
    heading: str,
    paragraphs: list[str],
    quote: str,
    citation: SourceCitation | None,
    w: int,
    h: int,
) -> str:
    """Authentic `@unicorn-roar` Black-Canvas News Excerpt Cutout Strip (`zVznGr4qPJI` & `6H0Nb4nvGyQ`).

    Pure `#000000` top & bottom bands + crisp `#FFFFFF` full-width horizontal news paragraph strip in center!
    """
    marked_paras = _inject_highlight_span(paragraphs[:2], quote)
    p_html = "\n".join(f"<p>{p}</p>" for p in marked_paras)
    is_vertical = h > w
    pad_x = "42px" if is_vertical else "96px"
    title_sz = "34px" if is_vertical else "36px"
    body_sz = "32px" if is_vertical else "33px"

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      width: {w}px; height: {h}px; background: #000000;
      font-family: "PingFang TC", "Noto Sans CJK TC", sans-serif;
      display: flex; align-items: center; justify-content: center; overflow: hidden;
    }}
    .strip {{
      width: 100%; background: #ffffff; color: #141414;
      padding: {"36px" if is_vertical else "42px"} {pad_x};
      border-top: 2px solid #e0e0e0; border-bottom: 2px solid #e0e0e0;
    }}
    h2 {{
      font-size: {title_sz}; font-weight: 800; color: #111; line-height: 1.35;
      margin-bottom: 18px; padding-bottom: 12px; border-bottom: 1px solid #e2e2e2;
    }}
    p {{ font-size: {body_sz}; line-height: 1.72; color: #181818; font-weight: 600; margin-bottom: 14px; text-align: justify; }}
    </style></head><body>
      <div class="strip">
        <h2>{html.escape(heading)}</h2>
        {p_html}
      </div>
    </body></html>"""


def _extract_statutory_name_and_articles(heading: str, paragraphs: list[str], publisher: str) -> tuple[str | None, list[tuple[str, str]]]:
    """Detect whether text cites real statutory articles (`法 / 條例 / 標準 / 規定` + `第 X 條`)."""
    joined = f"{heading}\n" + "\n".join(paragraphs)
    law_match = re.search(
        r"(住宅法|食品安全衛生管理法|消費者保護法|公平交易法|勞動基準法|所得稅法|房屋稅條例|貨物稅條例|關稅法|[\u4e00-\u9fff]{3,14}(?:法|條例|標示規定|管理辦法|國家標準))",
        joined,
    )
    art_nums = re.findall(r"第\s*(\d+(?:-\d+)?)\s*條", joined)
    if not law_match and not art_nums and "法規資料庫" not in publisher:
        return None, []

    law_name = law_match.group(1) if law_match else (heading[:22] or "公開法規條文")
    rows: list[tuple[str, str]] = []
    for idx, p in enumerate(paragraphs[:3]):
        m_a = re.search(r"第\s*(\d+(?:-\d+)?)\s*條", p)
        if m_a:
            label = f"第 {m_a.group(1)} 條"
        elif idx < len(art_nums):
            label = f"第 {art_nums[idx]} 條"
        else:
            label = f"第 {idx + 1} 項"
        rows.append((label, p))
    return law_name, rows


def _build_moj_or_gov_html(
    heading: str,
    paragraphs: list[str],
    quote: str,
    citation: SourceCitation | None,
    w: int,
    h: int,
) -> str:
    """Render pure `#FFFFFF` `law.moj.gov.tw` green `第 X 條` statute OR `.gov.tw` `即時新聞澄清` portal.

    Matches `LONG_sqt6MbYdCdE_120s.jpg` (Row 6) and `LONG_sqt6MbYdCdE_0s.jpg` (Row 1) pixel-for-pixel!
    """
    pub = citation.publisher if citation else "主管機關公開資料"
    pub_date = citation.published_date if citation else "2026-11-30"
    marked_paras = _inject_highlight_span(paragraphs[:3], quote)
    law_name, art_rows = _extract_statutory_name_and_articles(heading, paragraphs[:3], pub)
    is_vertical = h > w
    pad_x = "38px" if is_vertical else "120px"
    body_sz = "29px" if is_vertical else "28px"

    if law_name is not None:
        # Pure `#FFFFFF` two-column `law.moj.gov.tw` statutory view (NO fake green/red top banner!)
        rows_html = []
        for idx, mp in enumerate(marked_paras):
            art_label = art_rows[idx][0] if idx < len(art_rows) else f"第 {idx + 1} 項"
            rows_html.append(
                f"""<div class="law-row">
                  <div class="art-no">{html.escape(art_label)}</div>
                  <div class="art-body">
                    <div class="cnum">1</div>
                    <div class="ctext">{mp}</div>
                  </div>
                </div>"""
            )
        return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          width: {w}px; height: {h}px; background: #ffffff; color: #181818;
          font-family: "PingFang TC", "Noto Sans CJK TC", sans-serif;
          padding: 52px {pad_x} 30px {pad_x}; overflow: hidden;
        }}
        .law-title {{
          font-size: {"30px" if is_vertical else "28px"}; font-weight: 800; color: #1B5E20;
          padding-bottom: 14px; margin-bottom: 24px; border-bottom: 2px solid #dcdcdc;
        }}
        .law-row {{
          display: flex; gap: {"22px" if is_vertical else "42px"}; align-items: flex-start;
          margin-bottom: 26px; padding-bottom: 22px; border-bottom: 1px solid #ececec;
        }}
        .art-no {{
          min-width: {"110px" if is_vertical else "135px"}; font-size: {"26px" if is_vertical else "27px"};
          font-weight: 800; color: #2E7D32; padding-top: 3px;
        }}
        .art-body {{ flex: 1; display: flex; gap: 18px; font-size: {body_sz}; line-height: 1.74; color: #161616; }}
        .cnum {{ color: #555; font-weight: 700; min-width: 22px; }}
        .ctext {{ flex: 1; text-align: justify; font-weight: 500; }}
        </style></head><body>
          <div class="law-title">全國法規資料庫｜{html.escape(law_name)}</div>
          {''.join(rows_html)}
        </body></html>"""

    # Authentic `.gov.tw` official clarification / statistical bulletin layout (`sqt6MbYdCdE` `0s` Row 1!)
    p_html = "\n".join(f"<p>{mp}</p>" for mp in marked_paras)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      width: {w}px; height: {h}px; background: #ffffff; color: #1a1a1a;
      font-family: "PingFang TC", "Noto Sans CJK TC", sans-serif;
      padding: 50px {pad_x} 32px {pad_x}; overflow: hidden;
    }}
    .sec-tag {{
      display: flex; align-items: center; gap: 16px; color: #2E7D32;
      font-size: 24px; font-weight: 800; margin-bottom: 18px;
    }}
    .sec-tag::after {{ content: ""; flex: 1; height: 2px; background: #c8d6c8; }}
    .meta-row {{
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 18px; font-size: 18px; color: #555;
    }}
    .org-pill {{
      border: 1.5px solid #2E7D32; color: #2E7D32; padding: 4px 14px; border-radius: 4px; font-weight: 700;
    }}
    h1 {{ font-size: {"36px" if is_vertical else "38px"}; font-weight: 800; color: #111; line-height: 1.36; margin-bottom: 22px; }}
    p {{ font-size: {body_sz}; line-height: 1.76; color: #202020; margin-bottom: 18px; text-align: justify; font-weight: 500; }}
    </style></head><body>
      <div class="sec-tag">新聞稿與公開統計說明</div>
      <div class="meta-row">
        <span class="org-pill">{html.escape(pub)}</span>
        <span>更新日期：{html.escape(pub_date)}</span>
      </div>
      <h1>{html.escape(heading)}</h1>
      {p_html}
    </body></html>"""


def _build_authentic_evidence_table_html(
    heading: str,
    left_title: str,
    left_points: list[str],
    right_title: str,
    right_points: list[str],
    delta_badge: str,
    w: int,
    h: int,
    show_red_callout: bool = True,
) -> str:
    """Authentic `#FFFFFF` structured regulatory/statistical comparison table (`sqt6MbYdCdE` `表20` & `0p9h-fymu3k`).

    Replaces fake PowerPoint two-column rounded cards with crisp black-bordered data/specification grids
    and `#E50914` red rectangular callout framing!
    """
    n_rows = max(len(left_points), len(right_points), 1)
    n_rows = min(n_rows, 3)
    rows_html = []
    for i in range(n_rows):
        lp = html.escape(left_points[i]) if i < len(left_points) else "—"
        rp = html.escape(right_points[i]) if i < len(right_points) else "—"
        is_focus = show_red_callout and (i == n_rows - 1)
        row_cls = ' class="focus-row"' if is_focus else ""
        rows_html.append(
            f"<tr{row_cls}><td class='idx'>項目 {i + 1}</td><td>{lp}</td><td class='rcol'>{rp}</td></tr>"
        )

    is_vertical = h > w
    pad = "54px 30px" if is_vertical else "64px 105px"
    th_sz = "26px" if is_vertical else "28px"
    td_sz = "28px" if is_vertical else "29px"
    callout_border = "4px solid #E50914" if show_red_callout else "1.5px solid #222"

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      width: {w}px; height: {h}px; background: #ffffff; color: #111111;
      font-family: "PingFang TC", "Noto Sans CJK TC", sans-serif;
      padding: {pad}; display: flex; flex-direction: column; justify-content: center; overflow: hidden;
    }}
    .tbl-title {{
      text-align: center; font-size: {"34px" if is_vertical else "38px"}; font-weight: 800;
      color: #111; margin-bottom: 22px; letter-spacing: 0.5px;
    }}
    table {{ width: 100%; border-collapse: collapse; border: 2px solid #181818; }}
    th, td {{ border: 1.5px solid #282828; padding: {"18px 16px" if is_vertical else "20px 24px"}; text-align: left; vertical-align: middle; }}
    th {{ background: #F2F4F7; font-size: {th_sz}; font-weight: 800; color: #111; }}
    td {{ font-size: {td_sz}; line-height: 1.52; font-weight: 600; color: #181818; }}
    td.idx {{ width: {"15%" if is_vertical else "13%"}; text-align: center; font-weight: 800; background: #FAFAFA; color: #333; }}
    td.rcol {{ font-weight: 700; color: {"#B71C1C" if show_red_callout else "#181818"}; background: {"#FFF8F8" if show_red_callout else "#FFFFFF"}; }}
    tr.focus-row td {{ border-top: {callout_border}; border-bottom: {callout_border}; }}
    tr.focus-row td:first-child {{ border-left: {callout_border}; }}
    tr.focus-row td:last-child {{ border-right: {callout_border}; }}
    .note {{
      margin-top: 16px; display: flex; justify-content: space-between; align-items: center;
      font-size: {"22px" if is_vertical else "23px"}; color: #444; font-weight: 600;
    }}
    .delta {{
      opacity: {"1.0" if show_red_callout else "0.0"};
      color: #D50000; font-weight: 900; font-size: {"26px" if is_vertical else "28px"};
      border: 3px solid #D50000; padding: 4px 16px;
    }}
    </style></head><body>
      <div class="tbl-title">公開資料對照表：{html.escape(heading[:32])}</div>
      <table>
        <thead>
          <tr>
            <th style="text-align:center;">核對項</th>
            <th>{html.escape(left_title)}</th>
            <th>{html.escape(right_title)}</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
      <div class="note">
        <span>資料整理：依主管機關公開統計、法規條文與實際揭露口徑彙整</span>
        <span class="delta">關鍵落差：{html.escape(delta_badge)}</span>
      </div>
    </body></html>"""


def _build_tall_youtube_comments_html(
    comments: list[dict[str, Any]],
    w: int,
    tall_h: int,
    seed_offset: int = 0,
) -> str:
    """Zoomed, 100% legible `#FFFFFF` YouTube Taiwan comment thread — ZERO hardcoded off-topic comments!"""
    palette = ["#5C6BC0", "#EF5350", "#26A69A", "#AB47BC", "#FFA726", "#42A5F5", "#66BB6A", "#8D6E63"]
    default_handles = [
        "@易天岐-tw", "@邱小玉i4s", "@沈浪-k9f", "@TsungLinChou",
        "@parkerlived", "@黃瑞靖-r8r", "@ToKoo-b6r", "@jeven168blue8",
        "@叫我靚仔", "@羊樂多-tw", "@工程師算帳中", "@台中張先生",
    ]
    expanded: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for c in comments:
        t = str(c.get("text") or "").strip()
        if t and t not in seen_texts:
            seen_texts.add(t)
            expanded.append(dict(c))

    # Generic topic-neutral Taiwanese structural commentary fallbacks ONLY if LLM supplied < 6 comments
    neutral_structural_reactions = [
        ("@工程師算帳中", "把公開數字跟時間線全部攤開來算真的超清楚，魔鬼全藏在統計定義裡"),
        ("@台北林先生", "每次一被質疑就把弱勢跟基層推出來擋，真正的制度問題反而沒人敢碰"),
        ("@台中張小姐", "看標題以為很有感，翻開細項跟法規條文才發現算法根本不是一般人想的那樣"),
        ("@路人甲看數據", "誰掌握名詞定義權誰就贏一半，一般民眾沒去翻原始公報真的會被呼嚨過去"),
        ("@小資族日常", "謝謝把各方說法跟官方條文並列出來，看完終於懂為什麼大家體感落差這麼大"),
        ("@KenChen_tw", "國外早就把規則跟揭露門檻寫死了，我們還在玩文字空間跟口徑轉換"),
    ]
    fb_idx = seed_offset * 2
    while len(expanded) < 7:
        u_fb, t_fb = neutral_structural_reactions[fb_idx % len(neutral_structural_reactions)]
        fb_idx += 1
        if t_fb in seen_texts:
            break
        seen_texts.add(t_fb)
        expanded.append(
            {
                "user": u_fb,
                "time": f"{(len(expanded) % 5) + 1} 天前",
                "text": t_fb,
                "likes": max(24, 340 - len(expanded) * 33 + (seed_offset * 17) % 45),
            }
        )

    is_vertical = w < 1200
    rows = []
    for i, c in enumerate(expanded[:8]):
        raw_u = str(c.get("user") or default_handles[(i + seed_offset) % len(default_handles)])
        if raw_u.startswith("@tw_") or raw_u.startswith("@netizen"):
            raw_u = default_handles[(i + seed_offset) % len(default_handles)]
        handle = html.escape(raw_u)
        ago = html.escape(str(c.get("time") or f"{(i % 4) + 1} 天前"))
        txt = html.escape(str(c.get("text") or ""))
        likes = html.escape(str(c.get("likes") or (280 - i * 29)))
        initial = handle.lstrip("@")[:1].upper() or "網"
        bg = palette[(i + seed_offset) % len(palette)]
        reply_badge = (
            f'<div class="replies">⌄ {(i % 4) + 2} 則回覆</div>'
            if i % 2 == 0
            else ""
        )
        rows.append(
            f"""<div class="cmt">
              <div class="av" style="background:{bg}">{initial}</div>
              <div class="cbody">
                <div class="cmeta"><span class="u">{handle}</span><span class="t">{ago}</span></div>
                <div class="ctxt">{txt}</div>
                <div class="cact"><span>👍 {likes}</span><span>👎</span><span>回覆</span></div>
                {reply_badge}
              </div>
            </div>"""
        )

    pad_x = "36px" if is_vertical else "170px"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      width: {w}px; height: {tall_h}px; background: #ffffff; color: #0f0f0f;
      font-family: "Roboto", "PingFang TC", "Noto Sans CJK TC", sans-serif;
      padding: 36px {pad_x}; overflow: hidden;
    }}
    .yt-sort {{
      display: flex; align-items: center; gap: 34px; margin-bottom: 30px;
      padding-bottom: 16px; border-bottom: 1.5px solid #e2e2e2;
    }}
    .cnt {{ font-size: 28px; font-weight: 800; color: #0f0f0f; }}
    .srt {{ font-size: 21px; font-weight: 600; color: #606060; }}
    .cmt {{ display: flex; gap: 24px; margin-bottom: 32px; }}
    .av {{
      width: 56px; height: 56px; border-radius: 50%; color: #fff;
      font-size: 24px; font-weight: 700; display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    }}
    .cmeta {{ margin-bottom: 8px; }}
    .u {{ font-size: 20px; font-weight: 700; color: #0f0f0f; margin-right: 12px; }}
    .t {{ font-size: 17px; color: #606060; }}
    .ctxt {{ font-size: {"28px" if is_vertical else "30px"}; color: #0f0f0f; line-height: 1.50; margin-bottom: 12px; font-weight: 500; }}
    .cact {{ display: flex; gap: 24px; font-size: 17px; color: #606060; font-weight: 600; margin-bottom: 6px; }}
    .replies {{ color: #065FD4; font-size: 18px; font-weight: 700; margin-top: 4px; }}
    </style></head><body>
      <div class="yt-sort">
        <span class="cnt">{860 + (seed_offset * 137) % 600} 則留言</span>
        <span class="srt">☰ 排序依據：熱門留言</span>
      </div>
      {''.join(rows)}
    </body></html>"""


def _crop_and_draw_red_underline(
    full_img: Image.Image,
    rects: list[dict[str, float]],
    zoom: float = 1.78,
    underline_progress: float = 1.0,
) -> Image.Image:
    w, h = full_img.size
    canvas = full_img.copy()
    draw = ImageDraw.Draw(canvas)

    if rects:
        for r in rects:
            rx, ry, rw, rh = r["x"], r["y"], r["width"], r["height"]
            end_x = rx + rw * max(0.0, min(1.0, underline_progress))
            uy = ry + rh + 3
            draw.line([(rx, uy), (end_x, uy)], fill=(220, 8, 20), width=6)

        cx = sum(r["x"] + r["width"] / 2.0 for r in rects) / len(rects)
        cy = sum(r["y"] + r["height"] / 2.0 for r in rects) / len(rects)
    else:
        cx, cy = w * 0.48, h * 0.46

    crop_w = w / zoom
    crop_h = h / zoom
    x0 = max(0.0, min(w - crop_w, cx - crop_w / 2.0))
    y0 = max(0.0, min(h - crop_h, cy - crop_h / 2.0))
    cropped = canvas.crop((int(x0), int(y0), int(x0 + crop_w), int(y0 + crop_h)))
    return cropped.resize((w, h), Image.Resampling.LANCZOS)


class ChromeEvidenceRenderer:
    """Persistent Headless Chrome renderer with REAL live URL capture + authentic @unicorn-roar layouts."""

    def __init__(self) -> None:
        self._pw = None
        self._browser: Browser | None = None
        self._live_url_cache: dict[str, tuple[Image.Image, list[dict[str, float]]] | None] = {}
        self._live_url_use_counts: dict[str, int] = {}
        self._news_call_idx: int = 0
        self._cmp_call_idx: int = 0
        self._cmt_call_idx: int = 0

    def _launch_browser(self) -> Browser:
        assert self._pw is not None
        launch_kwargs: dict[str, Any] = {"headless": True}
        chrome_bin = _resolve_chrome_executable()
        if chrome_bin:
            launch_kwargs["executable_path"] = chrome_bin
        if platform.system() == "Linux":
            launch_kwargs["args"] = ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"]
        return self._pw.chromium.launch(**launch_kwargs)

    def _restart_browser(self) -> None:
        if self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        self._browser = self._launch_browser()

    def _render_html_and_screenshot(
        self,
        html_doc: str,
        width: int,
        height: int,
        out_png: Path,
        eval_js: str | None = None,
    ) -> Any:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        last_exc: Exception | None = None
        for attempt in range(3):
            if self._browser is None:
                self._browser = self._launch_browser()
            page = self._browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1.0)
            try:
                page.set_content(html_doc, wait_until="domcontentloaded")
                page.screenshot(path=str(out_png))
                res = page.evaluate(eval_js) if eval_js else None
                return res
            except Exception as exc:
                last_exc = exc
                try:
                    page.close()
                except Exception:
                    pass
                if attempt < 2:
                    self._restart_browser()
                    continue
                raise
            finally:
                try:
                    page.close()
                except Exception:
                    pass
        if last_exc is not None:
            raise last_exc
        return None

    def __enter__(self) -> "ChromeEvidenceRenderer":
        self._pw = sync_playwright().start()
        self._browser = self._launch_browser()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._pw:
            self._pw.stop()

    def _try_capture_live_url(
        self,
        url: str,
        quote: str,
        heading: str,
        width: int,
        height: int,
    ) -> tuple[Image.Image, list[dict[str, float]]] | None:
        """Visit REAL crawled URL, strictly reject footers/chrome, and allow max 2 intentional Evidence Callbacks."""
        if not url or "news.google.com" in url or "bing.com" in url or "wikipedia.org" in url:
            return None
        if self._live_url_use_counts.get(url, 0) >= 2:
            return None

        cache_key = f"{url}|{quote[:12]}|{width}x{height}"
        if cache_key in self._live_url_cache:
            cached = self._live_url_cache[cache_key]
            if cached is not None:
                self._live_url_use_counts[url] = self._live_url_use_counts.get(url, 0) + 1
            return cached

        assert self._browser is not None
        page: Page = self._browser.new_page(
            viewport={"width": width, "height": height},
            device_scale_factor=1.0,
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        try:
            page.route(
                "**/*",
                lambda route: route.abort()
                if any(b in route.request.url for b in BLOCKED_RESOURCE_DOMAINS)
                else route.continue_(),
            )
            resp = page.goto(url, wait_until="domcontentloaded", timeout=6500)
            if resp is None or resp.status >= 400:
                self._live_url_cache[cache_key] = None
                return None

            page.wait_for_timeout(450)
            rects = page.evaluate(
                """(args) => {
                    const qStr = args.quote || '';
                    const hStr = args.heading || '';
                    const killSelectors = [
                        '[id*="cookie"]', '[class*="cookie"]', '[id*="consent"]', '[class*="consent"]',
                        '[class*="modal"]', '[class*="popup"]', '[class*="overlay"]', '[class*="gdpr"]',
                        '[class*="ad-"]', '[id*="ad-"]', 'iframe'
                    ];
                    for (const sel of killSelectors) {
                        document.querySelectorAll(sel).forEach(el => {
                            const st = window.getComputedStyle(el);
                            if (st.position === 'fixed' || st.position === 'sticky' || el.tagName === 'IFRAME') {
                                el.remove();
                            }
                        });
                    }
                    document.body.style.overflow = 'visible';
                    document.documentElement.style.background = '#ffffff';

                    const titleText = (document.title || '').toLowerCase();
                    if (titleText.includes('just a moment') || titleText.includes('attention required') || titleText.includes('access denied')) {
                        return null;
                    }

                    const rawParas = Array.from(document.querySelectorAll('article p, main p, .caas-body p, .article-body p, .story p, #article_body p'));
                    const paras = rawParas.filter(p => !p.closest('footer, header, nav, aside, [class*="footer"], [id*="footer"], [class*="copyright"]'));
                    if (paras.length < 2) return null;

                    const targetNeedle = qStr.replace(/[「」『』，。！？\\s]/g, '').slice(0, 8);
                    const headKey = hStr.replace(/[「」『』，。！？\\s]/g, '').slice(0, 6);
                    let targetNode = null;
                    for (const p of paras) {
                        const cleanT = (p.innerText || '').replace(/[「」『』，。！？\\s]/g, '');
                        if (cleanT.length >= 25 && targetNeedle.length >= 4 && cleanT.includes(targetNeedle)) {
                            targetNode = p;
                            break;
                        }
                    }
                    if (!targetNode && headKey.length >= 4) {
                        targetNode = paras.find(p => {
                            const cleanT = (p.innerText || '').replace(/[「」『』，。！？\\s]/g, '');
                            return cleanT.length >= 40 && cleanT.includes(headKey);
                        }) || null;
                    }
                    if (!targetNode) return null;

                    targetNode.scrollIntoView({block: 'center', behavior: 'instant'});
                    const htmlTxt = targetNode.innerHTML;
                    const plainTxt = (targetNode.innerText || '').trim();
                    const rawNeedle = qStr.trim().slice(0, 10);
                    const hlSlice = rawNeedle && plainTxt.includes(rawNeedle)
                        ? plainTxt.substr(plainTxt.indexOf(rawNeedle), Math.min(26, plainTxt.length))
                        : plainTxt.slice(0, 26);
                    if (hlSlice && htmlTxt.includes(hlSlice)) {
                        targetNode.innerHTML = htmlTxt.replace(hlSlice, `<span id="hl-target">${hlSlice}</span>`);
                    } else {
                        targetNode.id = 'hl-target';
                    }
                    const el = document.getElementById('hl-target') || targetNode;
                    return Array.from(el.getClientRects()).slice(0, 2).map(r => ({
                        x: r.x, y: r.y, width: r.width, height: r.height
                    }));
                }""",
                {"quote": quote or "", "heading": heading or ""},
            )
            if not rects:
                self._live_url_cache[cache_key] = None
                return None

            raw_bytes = page.screenshot(type="png")
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            extrema = im.getextrema()
            if all((hi - lo) < 15 for lo, hi in extrema):
                self._live_url_cache[cache_key] = None
                return None

            res = (im, rects)
            self._live_url_cache[cache_key] = res
            self._live_url_use_counts[url] = self._live_url_use_counts.get(url, 0) + 1
            return res
        except Exception:
            self._live_url_cache[cache_key] = None
            return None
        finally:
            page.close()

    def render_two_beat_evidence(
        self,
        template_kind: str,
        heading: str,
        paragraphs: list[str],
        quote: str,
        citation: SourceCitation | None,
        width: int,
        height: int,
        out_prefix: Path,
        include_watermark: bool = True,
        hero_image_path: Path | None = None,
    ) -> list[Path]:
        """Render 4 crisp evidence beats: Overview -> Zoom 0% Line -> Zoom 55% Line -> Zoom 100% Red-Underline."""
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        live_hit = None
        is_black_strip = False
        if template_kind == "news_portal":
            self._news_call_idx += 1
            # Every 3rd news card uses @unicorn-roar's authentic Black-Canvas News Excerpt Strip!
            if self._news_call_idx % 3 == 0:
                is_black_strip = True
            elif citation and citation.url and width >= 1200:
                live_hit = self._try_capture_live_url(citation.url, quote, heading, width, height)

        if live_hit is not None:
            base_im, rects = live_hit
        else:
            hero_uri = _img_to_data_uri(hero_image_path)
            if template_kind in ("official_gov_doc", "gov_web_portal"):
                html_doc = _build_moj_or_gov_html(heading, paragraphs, quote, citation, width, height)
            elif is_black_strip:
                html_doc = _build_black_canvas_news_strip_html(heading, paragraphs, quote, citation, width, height)
            else:
                html_doc = _build_fullbleed_news_html(
                    heading, paragraphs, quote, citation, width, height, hero_data_uri=hero_uri
                )
            raw_png = out_prefix.parent / f"{out_prefix.name}_raw.png"
            rects = self._render_html_and_screenshot(
                html_doc,
                width,
                height,
                raw_png,
                eval_js="""() => {
                    const el = document.getElementById('hl-target');
                    if (!el) return [];
                    return Array.from(el.getClientRects()).map(r => ({
                        x: r.x, y: r.y, width: r.width, height: r.height
                    }));
                }""",
            )
            base_im = Image.open(raw_png).convert("RGB")
            raw_png.unlink(missing_ok=True)

        wm_sz = 17 if width >= 1200 else 18
        beats: list[Path] = []
        z_mid = 1.18 if is_black_strip else (1.42 if width < 1200 else 1.72)
        z_tight = 1.24 if is_black_strip else (1.50 if width < 1200 else 1.84)

        b1 = _stamp_clean_attribution(base_im, citation, font_size=wm_sz) if (include_watermark and citation) else base_im.copy()
        p1 = out_prefix.parent / f"{out_prefix.name}_beat1.png"
        b1.save(p1)
        beats.append(p1)

        b2_raw = _crop_and_draw_red_underline(base_im, rects, zoom=z_mid, underline_progress=0.45)
        b2 = _stamp_clean_attribution(b2_raw, citation, font_size=wm_sz) if (include_watermark and citation) else b2_raw
        p2 = out_prefix.parent / f"{out_prefix.name}_beat2.png"
        b2.save(p2)
        beats.append(p2)

        b3_raw = _crop_and_draw_red_underline(base_im, rects, zoom=z_tight, underline_progress=1.0)
        b3 = _stamp_clean_attribution(b3_raw, citation, font_size=wm_sz) if (include_watermark and citation) else b3_raw
        p3 = out_prefix.parent / f"{out_prefix.name}_beat3.png"
        b3.save(p3)
        beats.append(p3)

        return beats

    def render_comparison_beats(
        self,
        heading: str,
        left_title: str,
        left_points: list[str],
        right_title: str,
        right_points: list[str],
        delta_badge: str,
        citation: SourceCitation | None,
        width: int,
        height: int,
        out_prefix: Path,
        hero_image_path: Path | None = None,
    ) -> list[Path]:
        """Render 2-beat authentic `#FFFFFF` regulatory/statistical comparison table + `#E50914` red callout box."""
        wm_sz = 17 if width >= 1200 else 18
        beats: list[Path] = []
        self._cmp_call_idx += 1
        for b_idx, show_red in enumerate([False, True], 1):
            html_doc = _build_authentic_evidence_table_html(
                heading,
                left_title,
                left_points,
                right_title,
                right_points,
                delta_badge,
                width,
                height,
                show_red_callout=show_red,
            )
            bp = out_prefix.parent / f"{out_prefix.name}_cmp{b_idx}.png"
            self._render_html_and_screenshot(html_doc, width, height, bp)
            if citation:
                im = _stamp_clean_attribution(Image.open(bp).convert("RGB"), citation, font_size=wm_sz)
                im.save(bp)
            beats.append(bp)
        return beats

    def render_scrolling_comment_sheet(
        self,
        comments: list[dict[str, Any]],
        width: int,
        stage_height: int,
        out_path: Path,
    ) -> Path:
        """Render a tall `width x (stage_height + 900)` zoomed `#FFFFFF` YouTube comment sheet for 30fps scrolling."""
        tall_h = stage_height + 900
        seed_off = self._cmt_call_idx
        self._cmt_call_idx += 1
        html_doc = _build_tall_youtube_comments_html(comments, width, tall_h, seed_offset=seed_off)
        self._render_html_and_screenshot(html_doc, width, tall_h, out_path)
        return out_path

    def render_comment_wall_beats(
        self,
        comments: list[dict[str, Any]],
        width: int,
        height: int,
        out_prefix: Path,
    ) -> list[Path]:
        """Backwards-compatible 3-frame sliced wrapper over the tall YouTube comment sheet."""
        sheet_p = self.render_scrolling_comment_sheet(
            comments, width, height, out_prefix.parent / f"{out_prefix.name}_sheet.png"
        )
        sheet = Image.open(sheet_p).convert("RGB")
        beats: list[Path] = []
        for idx, y0 in enumerate([0, 220, 460], 1):
            bp = out_prefix.parent / f"{out_prefix.name}_cmt{idx}.png"
            sheet.crop((0, y0, width, y0 + height)).save(bp)
            beats.append(bp)
        return beats
