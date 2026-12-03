"""V3 Live Commercial HD Video B-Roll & Signature Reaction Meme Engine for 獨角獸那麼叫 (@unicorn-roar).

Replaces frozen static AI stills with real 30fps moving live-action HD `.mp4` footage
(sourced from Mixkit's royalty-free commercial HD CDN) plus the channel's signature
reaction meme cutaways (`Huh?` white cat, fighting cats, shelf cat, red F mark, confused chart guy).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx

from unicorn_roar.config import ASSETS_DIR

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

FORBIDDEN_BROLL_TOKENS: frozenset[str] = frozenset(
    {
        "bedroom", "bed", "sleep", "couple", "romance", "romantic", "kiss", "love",
        "wedding", "bride", "party", "club", "dance", "dancing", "beach", "bikini",
        "swim", "fashion", "makeup", "beauty", "yoga", "gym", "fitness", "concert",
        "gaming", "christmas", "halloween", "vacation", "spa", "massage",
    }
)

PILLAR_VIDEO_SLUGS: dict[str, list[str]] = {
    "food_labeling": [
        "olive-oil", "cooking-oil", "supermarket", "grocery-store", "cooking",
        "salad", "kitchen", "food-factory", "laboratory", "bottles",
        "shopping-cart", "chef", "vegetables", "market", "food",
        "restaurant", "bakery", "frying", "warehouse", "cashier",
        "shopping", "packaging", "farmer", "nutrition",
    ],
    "consumer_pricing": [
        "supermarket", "coffee-shop", "cashier", "money", "shopping",
        "restaurant", "bakery", "receipt", "credit-card", "cafe",
        "market", "grocery-store", "food", "kitchen", "street",
        "store", "customer", "delivery", "calculator", "coins",
    ],
    "wage_labor_stats": [
        "office", "money", "working", "factory", "computer",
        "city-traffic", "calculator", "business-meeting", "commute", "semiconductor",
        "finance", "building", "typing", "subway", "crowd",
        "chart", "desk", " skyscraper", "street", "industry",
    ],
    "industry_policy": [
        "cargo-ship", "factory", "city-skyline", "money", "office",
        "traffic", "construction", "port", "technology", "stock-market",
        "energy", "warehouse", "engineer", "industry", "containers",
        "highway", "agriculture", "supermarket", "calculator",
    ],
    "macro_housing_policy": [
        "city-skyline", "construction", "building", "skyscraper", "city",
        "street", "urban", "money", "calculator", "office",
        "contract", "finance", "highway", "subway", "neighborhood",
        "window", "traffic", "crowd", "business-meeting", "chart",
    ],
}


def get_broll_cache_dir() -> Path:
    d = ASSETS_DIR / "broll_video_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_meme_pack_dir() -> Path:
    return ASSETS_DIR / "meme_pack"


def load_meme_clips() -> tuple[list[Path], Path | None]:
    """Return list of clean 1080p@30fps reaction meme `.mp4` clips and `huh_sfx.wav`."""
    mp = get_meme_pack_dir()
    manifest_p = mp / "meme_manifest.json"
    if not manifest_p.exists():
        return [], None
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    clips = [mp / item["file"] for item in data.get("clips", []) if (mp / item["file"]).exists()]
    sfx_name = data.get("sfx", {}).get("huh")
    sfx_p = (mp / sfx_name) if (sfx_name and (mp / sfx_name).exists()) else None
    return clips, sfx_p


def _discover_mixkit_video_ids(slug: str, client: httpx.Client, max_ids: int = 8) -> list[str]:
    slug_clean = re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-")
    if not slug_clean:
        return []
    try:
        r = client.get(f"https://mixkit.co/free-stock-video/{slug_clean}/")
        if r.status_code != 200:
            return []
        vids = list(
            dict.fromkeys(
                re.findall(r"https://assets\.mixkit\.co/videos/([0-9]+)/[0-9]+-[a-z0-9-]+\.mp4", r.text)
            )
        )
        return vids[:max_ids]
    except Exception:
        return []


def _download_mixkit_hd_mp4(vid_id: str, client: httpx.Client, out_dir: Path) -> Path | None:
    cached = out_dir / f"mixkit_{vid_id}.mp4"
    if cached.exists() and cached.stat().st_size > 150_000:
        return cached

    for suffix in ("720", "1080", "large", "360"):
        url = f"https://assets.mixkit.co/videos/{vid_id}/{vid_id}-{suffix}.mp4"
        try:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    continue
                tmp = out_dir / f"mixkit_{vid_id}.part"
                total = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                        fh.write(chunk)
                        total += len(chunk)
                        if total > 32 * 1024 * 1024:  # Cap huge raw files
                            break
                if total > 150_000:
                    tmp.replace(cached)
                    return cached
                tmp.unlink(missing_ok=True)
        except Exception:
            continue
    return None


def _is_safe_editorial_slug(slug: str) -> bool:
    parts = [p for p in slug.lower().split("-") if p]
    if not parts or len(slug) < 3:
        return False
    return not any(p in FORBIDDEN_BROLL_TOKENS for p in parts)


def fetch_episode_video_broll_pool(
    pillar: str,
    extra_keywords: list[str] | None = None,
    target_count: int = 20,
) -> list[Path]:
    """Fetch a diverse, strictly topic-relevant pool of commercial HD live-action `.mp4` B-roll clips."""
    cache_dir = get_broll_cache_dir()
    slug_index_path = cache_dir / "_slug_map.json"
    try:
        slug_map: dict[str, list[str]] = json.loads(slug_index_path.read_text(encoding="utf-8")) if slug_index_path.exists() else {}
    except Exception:
        slug_map = {}

    # Always prioritize pillar core slugs FIRST so episode opening & primary deck match the exact pillar!
    pillar_defaults = [s.strip() for s in PILLAR_VIDEO_SLUGS.get(pillar, PILLAR_VIDEO_SLUGS["consumer_pricing"]) if _is_safe_editorial_slug(s.strip())]
    slugs: list[str] = list(pillar_defaults[:10])
    if extra_keywords:
        for kw in extra_keywords:
            s = re.sub(r"[^a-z0-9]+", "-", kw.lower()).strip("-")
            if _is_safe_editorial_slug(s) and s not in slugs:
                slugs.append(s)
    for default_s in pillar_defaults[10:]:
        if default_s not in slugs:
            slugs.append(default_s)

    collected: list[Path] = []
    seen_ids: set[str] = set()

    with httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        per_slug_ids: list[tuple[str, list[str]]] = []
        for s in slugs[:28]:
            ids = _discover_mixkit_video_ids(s, client, max_ids=6)
            if ids:
                slug_map[s] = ids
                per_slug_ids.append((s, ids))
            elif s in slug_map:
                per_slug_ids.append((s, slug_map[s]))

        for round_idx in range(6):
            for s, id_list in per_slug_ids:
                if len(collected) >= target_count:
                    break
                if round_idx < len(id_list):
                    vid_id = id_list[round_idx]
                    if vid_id in seen_ids:
                        continue
                    seen_ids.add(vid_id)
                    dl = _download_mixkit_hd_mp4(vid_id, client, cache_dir)
                    if dl is not None:
                        collected.append(dl)
            if len(collected) >= target_count:
                break

    try:
        slug_index_path.write_text(json.dumps(slug_map, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    # Supplement ONLY from cached clips belonging to this pillar's allowed slugs (NEVER pull olive-oil into housing!)
    allowed_vid_ids = {vid for s in slugs for vid in slug_map.get(s, [])}
    if len(collected) < target_count and allowed_vid_ids:
        for vid in sorted(allowed_vid_ids):
            cand = cache_dir / f"mixkit_{vid}.mp4"
            if cand.exists() and cand not in collected and cand.stat().st_size > 150_000:
                collected.append(cand)
            if len(collected) >= target_count:
                break
    return collected


def pick_broll_clip(pool: list[Path], key: str, avoid_prev: Path | None = None) -> Path | None:
    if not pool:
        return None
    if len(pool) == 1:
        return pool[0]
    idx = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % len(pool)
    chosen = pool[idx]
    if avoid_prev is not None and chosen == avoid_prev:
        chosen = pool[(idx + 1) % len(pool)]
    return chosen
