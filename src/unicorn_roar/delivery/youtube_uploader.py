"""Multi-brand YouTube Data API v3 Scheduled Uploader (B850M Primary).

Features:
- Strict per-brand OAuth2 credential & channel binding isolation under
  `~/.config/unicorn-roar/youtube/<brand>/` (`client_secret.json`, `token.json`,
  `channel.json`, `schedule_ledger.json`).
- Daily / N-day Asia/Taipei (UTC+8) publishAt slot scheduling (default: Long 19:00,
  Short 21:00) with idempotent ledger tracking so re-runs never double-upload.
- Resumable chunked video upload (`videos.insert` with `privacyStatus="private"` +
  RFC 3339 `publishAt`) + automatic Long-video URL cross-link in Short description.
- Automatic Traditional Chinese (`zh-Hant`) `.srt` subtitle upload via `captions.insert`.
- Headless/SSH-tunnel OAuth authorization flow for B850M (`127.0.0.1:<port>`).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

from unicorn_roar.config import (
    get_youtube_brand_dir,
    load_channel_profile,
    resolve_brand_id,
)

# `youtube.force-ssl` is required for `captions.insert` in addition to `videos.insert`
# and `channels.list(mine=True)`.
YOUTUBE_SCOPES: list[str] = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]

MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000
MAX_TAGS_TOTAL_CHARS = 450
MIN_SCHEDULE_LEAD_MINUTES = 30
RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}

# YouTube Data API v3 Quota units (resets daily at 00:00 America/Los_Angeles)
QUOTA_TIMEZONE = "America/Los_Angeles"
QUOTA_VIDEO_INSERT = 1600
QUOTA_VIDEO_UPDATE = 50
QUOTA_CAPTION_INSERT = 400
QUOTA_THUMBNAIL_SET = 50
QUOTA_LIST_CALL = 1
DEFAULT_DAILY_QUOTA_LIMIT = 9000


class QuotaExceededError(RuntimeError):
    """Raised when local daily PT quota budget or YouTube API daily quota is exhausted."""

    def __init__(
        self,
        message: str,
        *,
        reset_at_taipei: str,
        used_units: int,
        limit_units: int,
    ) -> None:
        super().__init__(message)
        self.reset_at_taipei = reset_at_taipei
        self.used_units = used_units
        self.limit_units = limit_units


@dataclass(frozen=True)
class SchedulePolicy:
    timezone: str = "Asia/Taipei"
    interval_days: int = 7
    long_hour: int = 19
    long_minute: int = 0
    short_hour: int = 21
    short_minute: int = 0
    short_day_offset: int = 0
    preferred_weekday: int | None = None  # 0=Mon .. 6=Sun (e.g., 4=Fri matching @unicorn-roar)
    max_scheduled_buffer: int = 3         # Max future unpublished episodes to keep news topics fresh


@dataclass(frozen=True)
class BrandYouTubeSettings:
    brand: str
    channel_name: str
    expected_handle: str
    category_id: str
    default_language: str
    default_audio_language: str
    made_for_kids: bool
    upload_captions: bool
    upload_thumbnail: bool
    daily_quota_limit: int
    schedule: SchedulePolicy
    config_dir: Path

    @property
    def client_secret_path(self) -> Path:
        return self.config_dir / "client_secret.json"

    @property
    def token_path(self) -> Path:
        return self.config_dir / "token.json"

    @property
    def channel_path(self) -> Path:
        return self.config_dir / "channel.json"

    @property
    def ledger_path(self) -> Path:
        return self.config_dir / "schedule_ledger.json"

    @property
    def quota_ledger_path(self) -> Path:
        return self.config_dir / "quota_ledger.json"

    @property
    def queue_path(self) -> Path:
        return self.config_dir / "upload_queue.json"


def get_brand_youtube_settings(brand: str | None = None) -> BrandYouTubeSettings:
    bid = resolve_brand_id(brand)
    profile = load_channel_profile(bid)
    ch_cfg = profile.get("channel") or {}
    yt_cfg = profile.get("youtube") or {}
    sched_cfg = yt_cfg.get("schedule") or {}

    raw_pref_wd = sched_cfg.get("preferred_weekday")
    pref_wd = int(raw_pref_wd) if (raw_pref_wd is not None and str(raw_pref_wd).strip() != "") else None
    policy = SchedulePolicy(
        timezone=str(sched_cfg.get("timezone") or "Asia/Taipei"),
        interval_days=max(1, int(sched_cfg.get("interval_days", 7))),
        long_hour=int(sched_cfg.get("long_hour", 19)),
        long_minute=int(sched_cfg.get("long_minute", 0)),
        short_hour=int(sched_cfg.get("short_hour", 21)),
        short_minute=int(sched_cfg.get("short_minute", 0)),
        short_day_offset=int(sched_cfg.get("short_day_offset", 0)),
        preferred_weekday=(pref_wd % 7) if pref_wd is not None else None,
        max_scheduled_buffer=max(0, int(sched_cfg.get("max_scheduled_buffer", 3))),
    )
    return BrandYouTubeSettings(
        brand=bid,
        channel_name=str(ch_cfg.get("name") or bid),
        expected_handle=str(yt_cfg.get("expected_handle") or ch_cfg.get("handle") or "").strip(),
        category_id=str(yt_cfg.get("category_id") or "27"),
        default_language=str(yt_cfg.get("default_language") or "zh-Hant"),
        default_audio_language=str(yt_cfg.get("default_audio_language") or "zh-Hant"),
        made_for_kids=bool(yt_cfg.get("made_for_kids", False)),
        upload_captions=bool(yt_cfg.get("upload_captions", True)),
        upload_thumbnail=bool(yt_cfg.get("upload_thumbnail", True)),
        daily_quota_limit=max(1600, int(yt_cfg.get("daily_quota_limit", DEFAULT_DAILY_QUOTA_LIMIT))),
        schedule=policy,
        config_dir=get_youtube_brand_dir(bid),
    )


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    _ensure_private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def sanitize_youtube_title(title: str, max_chars: int = MAX_TITLE_CHARS) -> str:
    cleaned = re.sub(r"[<>]", "", (title or "").replace("\r", " ").replace("\n", " "))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned or "Untitled Video"
    return cleaned[: max_chars - 1].rstrip() + "…"


def sanitize_youtube_description(description: str, max_chars: int = MAX_DESCRIPTION_CHARS) -> str:
    cleaned = re.sub(r"[<>]", "", (description or "").replace("\r\n", "\n").replace("\r", "\n")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def sanitize_youtube_tags(raw_tags: list[str], extra_tags: list[str] | None = None) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    total_budget = 0
    for raw in [*(raw_tags or []), *(extra_tags or [])]:
        tag = re.sub(r"[<>]", "", str(raw or "")).strip().lstrip("#").strip()
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        # YouTube counts quotes around multi-word tags + comma separators toward 500-char limit.
        est_len = len(tag) + (3 if " " in tag else 1)
        if total_budget + est_len > MAX_TAGS_TOTAL_CHARS:
            continue
        seen.add(key)
        merged.append(tag)
        total_budget += est_len
    return merged


def inject_long_url_into_short_description(short_desc: str, long_video_id: str | None) -> str:
    if not long_video_id:
        return sanitize_youtube_description(short_desc)
    url = f"https://youtu.be/{long_video_id}"
    if url in short_desc or long_video_id in short_desc:
        return sanitize_youtube_description(short_desc)
    lines = (short_desc or "").splitlines()
    link_line = f"▶ 觀看完整正片：{url}"
    if lines and lines[0].strip().startswith("▶"):
        updated = "\n".join([lines[0], link_line, *lines[1:]])
    else:
        updated = f"{link_line}\n\n{short_desc}"
    if "#Shorts" not in updated and "#shorts" not in updated:
        updated = f"{updated.rstrip()}\n\n#Shorts"
    return sanitize_youtube_description(updated)


def extract_hashtags_from_text(text: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"#([\w\u4e00-\u9fff\-]+)", text or "")]


def load_schedule_ledger(settings: BrandYouTubeSettings) -> dict[str, Any]:
    if settings.ledger_path.exists():
        try:
            data = json.loads(settings.ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("episodes"), dict):
                return data
        except Exception:
            pass
    return {
        "brand": settings.brand,
        "channel_name": settings.channel_name,
        "episodes": {},
    }


def save_schedule_ledger(settings: BrandYouTubeSettings, ledger: dict[str, Any]) -> None:
    ledger["brand"] = settings.brand
    ledger["channel_name"] = settings.channel_name
    ledger["updated_at"] = dt.datetime.now(ZoneInfo(settings.schedule.timezone)).isoformat(timespec="seconds")
    _write_private_json(settings.ledger_path, ledger)


def next_quota_reset_taipei(settings: BrandYouTubeSettings, now: dt.datetime | None = None) -> dt.datetime:
    """Return next YouTube quota reset timestamp (00:05 America/Los_Angeles) in channel timezone."""
    pt_tz = ZoneInfo(QUOTA_TIMEZONE)
    ch_tz = ZoneInfo(settings.schedule.timezone)
    ref_pt = (now.astimezone(pt_tz) if now is not None else dt.datetime.now(pt_tz))
    next_day_pt = ref_pt.date() + dt.timedelta(days=1)
    reset_pt = dt.datetime(next_day_pt.year, next_day_pt.month, next_day_pt.day, 0, 5, 0, tzinfo=pt_tz)
    return reset_pt.astimezone(ch_tz)


def load_quota_usage(settings: BrandYouTubeSettings, now: dt.datetime | None = None) -> dict[str, Any]:
    """Load daily YouTube Data API v3 quota ledger keyed by Pacific Time date."""
    pt_tz = ZoneInfo(QUOTA_TIMEZONE)
    ref_pt = (now.astimezone(pt_tz) if now is not None else dt.datetime.now(pt_tz))
    today_pt = ref_pt.date().isoformat()
    reset_local = next_quota_reset_taipei(settings, now=ref_pt)

    raw: dict[str, Any] = {}
    if settings.quota_ledger_path.exists():
        try:
            raw = json.loads(settings.quota_ledger_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}

    if raw.get("date_pt") != today_pt:
        used = 0
        events: list[dict[str, Any]] = []
    else:
        used = max(0, int(raw.get("used_units", 0)))
        events = list(raw.get("events") or [])

    limit = settings.daily_quota_limit
    return {
        "brand": settings.brand,
        "date_pt": today_pt,
        "used_units": used,
        "limit_units": limit,
        "remaining_units": max(0, limit - used),
        "next_reset_taipei": reset_local.isoformat(timespec="seconds"),
        "events": events[-30:],
    }


def record_quota_usage(
    settings: BrandYouTubeSettings,
    units: int,
    action: str,
    *,
    now: dt.datetime | None = None,
    mark_exhausted: bool = False,
) -> dict[str, Any]:
    """Persist quota consumption into the per-brand Pacific Time daily quota ledger."""
    state = load_quota_usage(settings, now=now)
    new_used = state["limit_units"] if mark_exhausted else (state["used_units"] + max(0, int(units)))
    events = list(state.get("events") or [])
    events.append(
        {
            "at": dt.datetime.now(ZoneInfo(settings.schedule.timezone)).isoformat(timespec="seconds"),
            "action": action,
            "units": int(units),
            "mark_exhausted": bool(mark_exhausted),
        }
    )
    payload = {
        "brand": settings.brand,
        "date_pt": state["date_pt"],
        "used_units": new_used,
        "limit_units": state["limit_units"],
        "remaining_units": max(0, state["limit_units"] - new_used),
        "next_reset_taipei": state["next_reset_taipei"],
        "events": events[-50:],
    }
    _write_private_json(settings.quota_ledger_path, payload)
    return payload


def _is_quota_http_error(exc: Exception) -> bool:
    txt = str(exc or "").lower()
    if any(k in txt for k in ("quotaexceeded", "dailylimitexceeded", "uploadlimitexceeded", "quota exceeded")):
        return True
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    content = getattr(exc, "content", b"")
    if isinstance(content, bytes):
        content_s = content.decode("utf-8", errors="ignore").lower()
    else:
        content_s = str(content).lower()
    if status == 403 and any(k in content_s for k in ("quotaexceeded", "dailylimitexceeded", "uploadlimitexceeded")):
        return True
    return False


def _ensure_quota_available(
    settings: BrandYouTubeSettings,
    needed_units: int,
    action_label: str,
    *,
    enforce: bool = True,
) -> None:
    if not enforce:
        return
    q = load_quota_usage(settings)
    if q["remaining_units"] < needed_units:
        raise QuotaExceededError(
            f"Daily YouTube API quota budget reached for '{settings.brand}' "
            f"({q['used_units']}/{q['limit_units']} units used on PT {q['date_pt']}; "
            f"need {needed_units} units for {action_label}). "
            f"Auto-resumes after {q['next_reset_taipei']}.",
            reset_at_taipei=q["next_reset_taipei"],
            used_units=q["used_units"],
            limit_units=q["limit_units"],
        )


def _parse_iso_dt(value: str | None, tz: ZoneInfo) -> dt.datetime | None:
    if not value:
        return None
    raw = str(value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=tz)
        return parsed.astimezone(tz)
    except ValueError:
        return None


def compute_next_episode_slots(
    policy: SchedulePolicy,
    *,
    now: dt.datetime | None = None,
    start_date: dt.date | None = None,
    occupied_publish_times: list[dt.datetime] | None = None,
    min_lead_minutes: int = MIN_SCHEDULE_LEAD_MINUTES,
) -> tuple[dt.datetime, dt.datetime]:
    """Compute the next `(long_publish_at, short_publish_at)` pair in `policy.timezone`.

    Rules:
    - Long publishes at `long_hour:long_minute` on `candidate_date`.
    - Short publishes at `short_hour:short_minute` on `candidate_date + short_day_offset`.
    - Must be strictly in the future (`>= now + min_lead_minutes`).
    - Must be at least `interval_days` after the latest date already occupied in
      `occupied_publish_times` (and never collides with any existing scheduled date).
    """
    tz = ZoneInfo(policy.timezone)
    ref_now = (now.astimezone(tz) if now is not None else dt.datetime.now(tz))
    min_allowed = ref_now + dt.timedelta(minutes=min_lead_minutes)

    occupied_dates: set[dt.date] = set()
    latest_occupied_date: dt.date | None = None
    for occ in occupied_publish_times or []:
        occ_local = occ.astimezone(tz)
        d = occ_local.date()
        occupied_dates.add(d)
        if latest_occupied_date is None or d > latest_occupied_date:
            latest_occupied_date = d

    if start_date is not None:
        candidate_date = start_date
    elif latest_occupied_date is not None:
        candidate_date = max(
            ref_now.date(),
            latest_occupied_date + dt.timedelta(days=policy.interval_days),
        )
    else:
        candidate_date = ref_now.date()

    while True:
        if start_date is None and policy.preferred_weekday is not None:
            wd_delta = (policy.preferred_weekday - candidate_date.weekday()) % 7
            if wd_delta:
                candidate_date += dt.timedelta(days=wd_delta)
        long_dt = dt.datetime(
            candidate_date.year,
            candidate_date.month,
            candidate_date.day,
            policy.long_hour,
            policy.long_minute,
            0,
            tzinfo=tz,
        )
        short_date = candidate_date + dt.timedelta(days=policy.short_day_offset)
        short_dt = dt.datetime(
            short_date.year,
            short_date.month,
            short_date.day,
            policy.short_hour,
            policy.short_minute,
            0,
            tzinfo=tz,
        )
        if short_dt <= long_dt:
            short_dt = short_dt + dt.timedelta(days=1)

        if long_dt < min_allowed or candidate_date in occupied_dates:
            step = 7 if (start_date is None and policy.preferred_weekday is not None) else 1
            candidate_date += dt.timedelta(days=step)
            continue
        return long_dt, short_dt


def _collect_ledger_publish_times(ledger: dict[str, Any], tz: ZoneInfo) -> list[dt.datetime]:
    times: list[dt.datetime] = []
    for ep_rec in (ledger.get("episodes") or {}).values():
        if not isinstance(ep_rec, dict):
            continue
        for track in ("long", "short"):
            rec = ep_rec.get(track)
            if not isinstance(rec, dict):
                continue
            parsed = _parse_iso_dt(rec.get("publish_at_taipei") or rec.get("publish_at_utc"), tz)
            if parsed is not None:
                times.append(parsed)
    return times


def load_episode_upload_bundle(
    run_dir: Path,
    brand: str | None = None,
    *,
    auto_generate_thumbnail: bool = True,
) -> dict[str, Any]:
    """Load video paths, SRT paths, 16:9 thumbnail, titles, descriptions, and SEO tags for a rendered run."""
    run_path = Path(run_dir).resolve()
    summary_path = run_path / "06_run_summary.json"
    blueprint_path = run_path / "03_episode_blueprint.json"
    out_dir = run_path / "output"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8")) if blueprint_path.exists() else {}

    resolved_brand = resolve_brand_id(brand or summary.get("brand"))
    settings = get_brand_youtube_settings(resolved_brand)

    long_mp4 = out_dir / "long_episode_1080p.mp4"
    short_mp4 = out_dir / "short_promo_1080x1920.mp4"
    long_srt = out_dir / "long_episode.zh-TW.srt"
    short_srt = out_dir / "short_promo.zh-TW.srt"
    long_thumb = out_dir / "long_thumbnail_1280x720.jpg"
    long_desc_file = out_dir / "youtube_long_description.txt"
    short_desc_file = out_dir / "youtube_short_description.txt"

    if auto_generate_thumbnail and settings.upload_thumbnail and not (long_thumb.is_file() and long_thumb.stat().st_size > 10_000):
        try:
            from unicorn_roar.visuals.thumbnail_gen import generate_episode_thumbnail

            long_thumb = generate_episode_thumbnail(
                run_path,
                blueprint=blueprint or None,
                brand=resolved_brand,
                output_path=long_thumb,
            )
        except Exception as thumb_gen_exc:
            print(f"  [WARN] Auto thumbnail generation skipped for {run_path.name}: {thumb_gen_exc}", flush=True)

    raw_long_title = (
        summary.get("long_title")
        or (blueprint.get("long_video") or {}).get("title")
        or run_path.name
    )
    raw_short_title = (
        summary.get("short_title")
        or (blueprint.get("short_video") or {}).get("title")
        or raw_long_title
    )
    raw_long_desc = (
        long_desc_file.read_text(encoding="utf-8")
        if long_desc_file.exists()
        else str(blueprint.get("long_description") or raw_long_title)
    )
    raw_short_desc = (
        short_desc_file.read_text(encoding="utf-8")
        if short_desc_file.exists()
        else str(blueprint.get("short_description") or raw_short_title)
    )

    seo_tags = list((blueprint.get("long_video") or {}).get("seo_tags") or [])
    long_tags = sanitize_youtube_tags(
        seo_tags,
        extra_tags=[settings.channel_name, *extract_hashtags_from_text(raw_long_desc)],
    )
    short_tags = sanitize_youtube_tags(
        ["Shorts", *seo_tags],
        extra_tags=[settings.channel_name, *extract_hashtags_from_text(raw_short_title)],
    )

    thumb_ready = long_thumb.is_file() and long_thumb.stat().st_size > 5_000
    return {
        "brand": resolved_brand,
        "run_id": str(summary.get("run_id") or run_path.name),
        "run_dir": str(run_path),
        "long": {
            "video_path": long_mp4,
            "srt_path": long_srt if long_srt.exists() else None,
            "thumbnail_path": long_thumb if thumb_ready else None,
            "thumbnail_kb": round(long_thumb.stat().st_size / 1024, 1) if thumb_ready else 0.0,
            "title": sanitize_youtube_title(raw_long_title),
            "description": sanitize_youtube_description(raw_long_desc),
            "tags": long_tags,
            "exists": long_mp4.is_file() and long_mp4.stat().st_size > 100_000,
            "size_mb": round(long_mp4.stat().st_size / (1024 * 1024), 2) if long_mp4.exists() else 0.0,
        },
        "short": {
            "video_path": short_mp4,
            "srt_path": short_srt if short_srt.exists() else None,
            "title": sanitize_youtube_title(raw_short_title),
            "description": sanitize_youtube_description(raw_short_desc),
            "tags": short_tags,
            "exists": short_mp4.is_file() and short_mp4.stat().st_size > 100_000,
            "size_mb": round(short_mp4.stat().st_size / (1024 * 1024), 2) if short_mp4.exists() else 0.0,
        },
    }


def validate_client_secret_file(secret_path: Path) -> dict[str, Any]:
    if not secret_path.is_file():
        raise FileNotFoundError(f"OAuth client_secret.json not found: {secret_path}")
    data = json.loads(secret_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not any(k in data for k in ("installed", "web")):
        raise ValueError(
            "Invalid Google OAuth client_secret.json: expected top-level 'installed' (Desktop app) or 'web' key."
        )
    section_key = "installed" if "installed" in data else "web"
    section = data[section_key]
    for req_k in ("client_id", "client_secret", "auth_uri", "token_uri"):
        if not section.get(req_k):
            raise ValueError(f"Invalid OAuth client_secret.json: missing '{section_key}.{req_k}'.")
    return {
        "client_type": section_key,
        "project_id": section.get("project_id", ""),
        "client_id_prefix": str(section["client_id"])[:18] + "...",
    }


def install_client_secret(brand: str, source_file: Path) -> dict[str, Any]:
    settings = get_brand_youtube_settings(brand)
    info = validate_client_secret_file(source_file)
    _ensure_private_dir(settings.config_dir)
    raw = source_file.read_text(encoding="utf-8")
    settings.client_secret_path.write_text(raw, encoding="utf-8")
    try:
        os.chmod(settings.client_secret_path, 0o600)
    except OSError:
        pass
    return {
        "ok": True,
        "brand": settings.brand,
        "dest": str(settings.client_secret_path),
        **info,
    }


def _require_google_deps() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise RuntimeError(
            "Missing YouTube API dependencies. Install with: "
            "pip install google-api-python-client google-auth-oauthlib google-auth-httplib2"
        ) from exc
    return Request, Credentials, InstalledAppFlow, build, MediaFileUpload


def _fetch_authenticated_channel(youtube: Any) -> dict[str, Any]:
    resp = youtube.channels().list(part="snippet,contentDetails", mine=True).execute()
    items = resp.get("items") or []
    if not items:
        raise RuntimeError(
            "Authenticated Google account has no YouTube channel. "
            "Please select the Brand Account / YouTube channel during Google OAuth consent."
        )
    ch = items[0]
    snip = ch.get("snippet") or {}
    uploads_pid = ((ch.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads", "")
    return {
        "channel_id": ch["id"],
        "title": snip.get("title", ""),
        "custom_url": snip.get("customUrl", ""),
        "uploads_playlist_id": uploads_pid,
    }


def authorize_brand_youtube(
    brand: str,
    *,
    port: int = 8765,
    open_browser: bool = False,
    manual: bool = False,
    redirect_url_or_code: str | None = None,
    allow_handle_mismatch: bool = False,
) -> dict[str, Any]:
    """Run OAuth2 Desktop App flow for `brand` and bind verified channel metadata."""
    Request, _, InstalledAppFlow, build, _ = _require_google_deps()
    settings = get_brand_youtube_settings(brand)
    validate_client_secret_file(settings.client_secret_path)

    flow = InstalledAppFlow.from_client_secrets_file(
        str(settings.client_secret_path),
        scopes=YOUTUBE_SCOPES,
    )

    if manual:
        redirect_uri = f"http://127.0.0.1:{port}/"
        flow.redirect_uri = redirect_uri
        auth_url, _ = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
        )
        raw_input = redirect_url_or_code
        if not raw_input:
            print("\n=== YouTube OAuth 手動授權連結（請在瀏覽器開啟） ===", flush=True)
            print(auth_url, flush=True)
            print(
                f"\n授權完成後瀏覽器會導向 {redirect_uri}?code=... （頁面無法連線沒關係），"
                "請直接複製瀏覽器網址列整串 URL 貼上並按 Enter：",
                flush=True,
            )
            raw_input = input("Redirect URL 或 code: ").strip()
        code = raw_input.strip()
        if code.startswith("http://") or code.startswith("https://"):
            parsed_q = parse_qs(urlparse(code).query)
            if not parsed_q.get("code"):
                raise ValueError("Pasted redirect URL does not contain a 'code' query parameter.")
            code = parsed_q["code"][0]
        flow.fetch_token(code=code)
        creds = flow.credentials
    else:
        print(
            f"\n[YouTube OAuth] Listening on http://127.0.0.1:{port}/ for brand={settings.brand} "
            f"(expected={settings.expected_handle or settings.channel_name})...",
            flush=True,
        )
        creds = flow.run_local_server(
            host="127.0.0.1",
            port=port,
            open_browser=open_browser,
            access_type="offline",
            prompt="consent",
            authorization_prompt_message=(
                "\n請在你的瀏覽器開啟以下 Google 授權網址，並選擇對應的 YouTube 頻道帳號：\n{url}\n"
            ),
            success_message="YouTube OAuth 授權成功！您可以關閉此分頁並回到終端機。",
        )

    if creds.expired and creds.refresh_token:
        creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    ch_info = _fetch_authenticated_channel(youtube)

    expected_h = settings.expected_handle.lower().strip()
    actual_h = str(ch_info.get("custom_url") or "").lower().strip()
    handle_matches = (not expected_h) or (not actual_h) or (expected_h == actual_h)
    if not handle_matches and not allow_handle_mismatch:
        raise RuntimeError(
            f"Channel handle mismatch! Brand '{settings.brand}' expects '{settings.expected_handle}', "
            f"but you authorized '{ch_info['title']}' ({ch_info['custom_url']}, id={ch_info['channel_id']}). "
            "Token was NOT saved. Re-run with the correct YouTube Brand Account, or pass "
            "--allow-handle-mismatch if this channel uses a different custom handle."
        )

    _ensure_private_dir(settings.config_dir)
    settings.token_path.write_text(creds.to_json(), encoding="utf-8")
    try:
        os.chmod(settings.token_path, 0o600)
    except OSError:
        pass

    bound_record = {
        "brand": settings.brand,
        "expected_handle": settings.expected_handle,
        **ch_info,
        "bound_at": dt.datetime.now(ZoneInfo(settings.schedule.timezone)).isoformat(timespec="seconds"),
    }
    _write_private_json(settings.channel_path, bound_record)
    return {
        "ok": True,
        "brand": settings.brand,
        "token_path": str(settings.token_path),
        "channel": bound_record,
        "has_refresh_token": bool(creds.refresh_token),
    }


def _load_youtube_service_and_verify(
    settings: BrandYouTubeSettings,
    *,
    allow_handle_mismatch: bool = False,
) -> tuple[Any, dict[str, Any]]:
    Request, Credentials, _, build, _ = _require_google_deps()
    if not settings.token_path.is_file():
        raise FileNotFoundError(
            f"YouTube OAuth token missing for brand '{settings.brand}': {settings.token_path}. "
            f"Run `scripts/youtube_upload.py auth --brand {settings.brand}` first."
        )

    creds = Credentials.from_authorized_user_file(str(settings.token_path), YOUTUBE_SCOPES)
    if creds.expired:
        if not creds.refresh_token:
            raise RuntimeError(
                f"YouTube OAuth token expired and has no refresh_token for brand '{settings.brand}'. "
                f"Re-run `scripts/youtube_upload.py auth --brand {settings.brand}`."
            )
        creds.refresh(Request())
        settings.token_path.write_text(creds.to_json(), encoding="utf-8")
        try:
            os.chmod(settings.token_path, 0o600)
        except OSError:
            pass

    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
    live_ch = _fetch_authenticated_channel(youtube)

    if settings.channel_path.is_file():
        bound = json.loads(settings.channel_path.read_text(encoding="utf-8"))
        if bound.get("channel_id") and bound["channel_id"] != live_ch["channel_id"]:
            raise RuntimeError(
                f"Channel identity guard tripped for '{settings.brand}'! "
                f"Bound channel_id={bound['channel_id']} ({bound.get('title')}), "
                f"but token resolves to {live_ch['channel_id']} ({live_ch['title']}). Aborting upload."
            )
    elif settings.expected_handle and live_ch.get("custom_url") and not allow_handle_mismatch:
        if settings.expected_handle.lower() != str(live_ch["custom_url"]).lower():
            raise RuntimeError(
                f"Channel handle guard tripped: expected {settings.expected_handle}, got {live_ch['custom_url']}."
            )
    return youtube, live_ch


def verify_brand_youtube(brand: str) -> dict[str, Any]:
    settings = get_brand_youtube_settings(brand)
    has_secret = settings.client_secret_path.is_file()
    has_token = settings.token_path.is_file()
    if not has_secret or not has_token:
        return {
            "ok": False,
            "brand": settings.brand,
            "channel_name": settings.channel_name,
            "expected_handle": settings.expected_handle,
            "config_dir": str(settings.config_dir),
            "has_client_secret": has_secret,
            "has_token": has_token,
            "message": "OAuth credentials not initialized yet.",
        }
    _, live_ch = _load_youtube_service_and_verify(settings)
    ledger = load_schedule_ledger(settings)
    tz = ZoneInfo(settings.schedule.timezone)
    next_long, next_short = compute_next_episode_slots(
        settings.schedule,
        occupied_publish_times=_collect_ledger_publish_times(ledger, tz),
    )
    return {
        "ok": True,
        "brand": settings.brand,
        "config_dir": str(settings.config_dir),
        "channel": live_ch,
        "uploaded_episodes_count": len(ledger.get("episodes") or {}),
        "next_available_slot": {
            "long_taipei": next_long.isoformat(timespec="seconds"),
            "short_taipei": next_short.isoformat(timespec="seconds"),
        },
        "quota": load_quota_usage(settings),
    }


def get_brand_youtube_status(brand: str) -> dict[str, Any]:
    """Return local credential status, bound channel info, ledger, quota, and next available slot (no network call)."""
    settings = get_brand_youtube_settings(brand)
    ledger = load_schedule_ledger(settings)
    tz = ZoneInfo(settings.schedule.timezone)
    occupied = _collect_ledger_publish_times(ledger, tz)
    next_l, next_s = compute_next_episode_slots(settings.schedule, occupied_publish_times=occupied)
    return {
        "brand": settings.brand,
        "channel_name": settings.channel_name,
        "expected_handle": settings.expected_handle,
        "config_dir": str(settings.config_dir),
        "has_client_secret": settings.client_secret_path.is_file(),
        "has_token": settings.token_path.is_file(),
        "bound_channel": json.loads(settings.channel_path.read_text(encoding="utf-8"))
        if settings.channel_path.is_file()
        else None,
        "schedule_policy": {
            "timezone": settings.schedule.timezone,
            "interval_days": settings.schedule.interval_days,
            "long_time": f"{settings.schedule.long_hour:02d}:{settings.schedule.long_minute:02d}",
            "short_time": f"{settings.schedule.short_hour:02d}:{settings.schedule.short_minute:02d}",
        },
        "quota": load_quota_usage(settings),
        "next_available_slot": {
            "long_taipei": next_l.isoformat(timespec="seconds"),
            "short_taipei": next_s.isoformat(timespec="seconds"),
        },
        "episodes": ledger.get("episodes") or {},
    }


def _fetch_channel_scheduled_times(youtube: Any, channel_info: dict[str, Any], tz: ZoneInfo) -> list[dt.datetime]:
    """Low-quota (2 units) lookup of upcoming scheduled publishAt timestamps on the bound channel."""
    uploads_pid = channel_info.get("uploads_playlist_id")
    if not uploads_pid:
        return []
    try:
        pl = youtube.playlistItems().list(
            part="contentDetails",
            playlistId=uploads_pid,
            maxResults=50,
        ).execute()
        vids = [it["contentDetails"]["videoId"] for it in (pl.get("items") or []) if it.get("contentDetails", {}).get("videoId")]
        if not vids:
            return []
        vresp = youtube.videos().list(
            part="status",
            id=",".join(vids[:50]),
        ).execute()
        out: list[dt.datetime] = []
        now_local = dt.datetime.now(tz)
        for item in vresp.get("items") or []:
            st = item.get("status") or {}
            pub = _parse_iso_dt(st.get("publishAt"), tz)
            if pub is not None and pub >= now_local - dt.timedelta(hours=1):
                out.append(pub)
        return out
    except Exception:
        return []


def _execute_resumable_upload(request: Any, label: str, max_retries: int = 6) -> dict[str, Any]:
    from googleapiclient.errors import HttpError

    response = None
    retry = 0
    last_pct = -1
    while response is None:
        try:
            status, response = request.next_chunk()
            if status is not None:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 20 or pct == 100:
                    print(f"  [YouTube Upload] {label}: {pct}%", flush=True)
                    last_pct = pct
        except HttpError as err:
            code = getattr(err.resp, "status", None)
            if code in RETRYABLE_HTTP_STATUS and retry < max_retries:
                retry += 1
                wait_s = min(60, 2**retry)
                print(f"  [WARN] {label} HTTP {code}, retrying in {wait_s}s ({retry}/{max_retries})...", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except OSError as err:
            if retry < max_retries:
                retry += 1
                wait_s = min(60, 2**retry)
                print(f"  [WARN] {label} network error ({err}), retrying in {wait_s}s ({retry}/{max_retries})...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    return response


def _upload_video_track(
    youtube: Any,
    *,
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    settings: BrandYouTubeSettings,
    publish_at_local: dt.datetime | None,
    label: str,
) -> dict[str, Any]:
    _, _, _, _, MediaFileUpload = _require_google_deps()
    status_body: dict[str, Any] = {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": settings.made_for_kids,
        "embeddable": True,
        "publicStatsViewable": True,
    }
    publish_utc_str: str | None = None
    publish_taipei_str: str | None = None
    if publish_at_local is not None:
        publish_utc_str = publish_at_local.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        publish_taipei_str = publish_at_local.isoformat(timespec="seconds")
        status_body["publishAt"] = publish_utc_str

    body = {
        "snippet": {
            "title": sanitize_youtube_title(title),
            "description": sanitize_youtube_description(description),
            "tags": tags,
            "categoryId": settings.category_id,
            "defaultLanguage": settings.default_language,
            "defaultAudioLanguage": settings.default_audio_language,
        },
        "status": status_body,
    }
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = _execute_resumable_upload(req, label=label)
    vid_id = resp["id"]
    return {
        "video_id": vid_id,
        "url": f"https://youtu.be/{vid_id}",
        "studio_url": f"https://studio.youtube.com/video/{vid_id}/edit",
        "title": body["snippet"]["title"],
        "privacy_status": "private",
        "publish_at_taipei": publish_taipei_str,
        "publish_at_utc": publish_utc_str,
        "uploaded_at": dt.datetime.now(ZoneInfo(settings.schedule.timezone)).isoformat(timespec="seconds"),
    }


def _upload_srt_caption(
    youtube: Any,
    *,
    video_id: str,
    srt_path: Path,
    language: str = "zh-Hant",
    name: str = "繁體中文",
) -> dict[str, Any]:
    _, _, _, _, MediaFileUpload = _require_google_deps()
    media = MediaFileUpload(str(srt_path), mimetype="application/octet-stream", resumable=True)
    req = youtube.captions().insert(
        part="snippet",
        body={
            "snippet": {
                "videoId": video_id,
                "language": language,
                "name": name,
                "isDraft": False,
            }
        },
        media_body=media,
    )
    resp = _execute_resumable_upload(req, label=f"caption:{video_id}")
    return {
        "ok": True,
        "caption_id": resp.get("id"),
        "language": language,
        "srt_file": srt_path.name,
    }


def _upload_video_thumbnail(
    youtube: Any,
    *,
    video_id: str,
    thumbnail_path: Path,
    max_retries: int = 4,
) -> dict[str, Any]:
    _, _, _, _, MediaFileUpload = _require_google_deps()
    from googleapiclient.errors import HttpError

    mimetype = "image/png" if thumbnail_path.suffix.lower() == ".png" else "image/jpeg"
    retry = 0
    while True:
        try:
            media = MediaFileUpload(str(thumbnail_path), mimetype=mimetype, resumable=False)
            resp = youtube.thumbnails().set(videoId=video_id, media_body=media).execute()
            items = resp.get("items") or []
            thumb_url = ""
            if items and isinstance(items[0], dict):
                thumb_url = str(((items[0].get("high") or items[0].get("default") or {}).get("url")) or "")
            return {
                "ok": True,
                "thumbnail_file": thumbnail_path.name,
                "thumbnail_url": thumb_url,
            }
        except HttpError as err:
            code = getattr(err.resp, "status", None)
            if code in RETRYABLE_HTTP_STATUS and retry < max_retries:
                retry += 1
                wait_s = min(30, 2**retry)
                print(f"  [WARN] thumbnail:{video_id} HTTP {code}, retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except OSError as err:
            if retry < max_retries:
                retry += 1
                wait_s = min(30, 2**retry)
                print(f"  [WARN] thumbnail:{video_id} network error ({err}), retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise


def plan_or_upload_episodes(
    run_dirs: list[Path],
    *,
    brand: str | None = None,
    dry_run: bool = False,
    private_only: bool = False,
    only_track: str = "both",
    start_date: dt.date | None = None,
    interval_days: int | None = None,
    skip_captions: bool = False,
    skip_thumbnail: bool = False,
    sync_channel_schedule: bool = True,
    enforce_quota_guard: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Plan (`dry_run=True`) or execute scheduled YouTube uploads for one or more episodes."""
    if not run_dirs:
        raise ValueError("At least one run_dir is required.")
    if only_track not in ("both", "long", "short"):
        raise ValueError("only_track must be one of: both, long, short")

    bundles = [
        load_episode_upload_bundle(p, brand=brand, auto_generate_thumbnail=not skip_thumbnail)
        for p in run_dirs
    ]
    target_brand = resolve_brand_id(brand or bundles[0]["brand"])
    for b in bundles:
        if b["brand"] != target_brand:
            raise ValueError(
                f"Mixed brands in single upload batch: {b['run_id']} is '{b['brand']}', expected '{target_brand}'."
            )

    settings = get_brand_youtube_settings(target_brand)
    policy = SchedulePolicy(
        timezone=settings.schedule.timezone,
        interval_days=max(1, interval_days) if interval_days is not None else settings.schedule.interval_days,
        long_hour=settings.schedule.long_hour,
        long_minute=settings.schedule.long_minute,
        short_hour=settings.schedule.short_hour,
        short_minute=settings.schedule.short_minute,
        short_day_offset=settings.schedule.short_day_offset,
    )
    tz = ZoneInfo(policy.timezone)
    ledger = load_schedule_ledger(settings)
    occupied: list[dt.datetime] = _collect_ledger_publish_times(ledger, tz)

    youtube = None
    channel_info: dict[str, Any] | None = None
    if not dry_run:
        youtube, channel_info = _load_youtube_service_and_verify(settings)
        record_quota_usage(settings, QUOTA_LIST_CALL, "channels.list")
        if sync_channel_schedule:
            occupied.extend(_fetch_channel_scheduled_times(youtube, channel_info, tz))
            record_quota_usage(settings, QUOTA_LIST_CALL * 2, "schedule_sync")

    upload_captions = settings.upload_captions and not skip_captions
    upload_thumbnail = settings.upload_thumbnail and not skip_thumbnail
    results: list[dict[str, Any]] = []
    next_start_date = start_date

    for bundle in bundles:
        run_id = bundle["run_id"]
        ep_ledger = dict((ledger.get("episodes") or {}).get(run_id) or {})
        need_long = only_track in ("both", "long")
        need_short = only_track in ("both", "short")

        if need_long and not bundle["long"]["exists"]:
            raise FileNotFoundError(f"Missing Long MP4 for {run_id}: {bundle['long']['video_path']}")
        if need_short and not bundle["short"]["exists"]:
            raise FileNotFoundError(f"Missing Short MP4 for {run_id}: {bundle['short']['video_path']}")

        existing_long = ep_ledger.get("long") if not force else None
        existing_short = ep_ledger.get("short") if not force else None

        long_slot: dt.datetime | None = None
        short_slot: dt.datetime | None = None
        if not private_only:
            if existing_long and existing_long.get("publish_at_taipei"):
                long_slot = _parse_iso_dt(existing_long["publish_at_taipei"], tz)
                short_date = long_slot.date() + dt.timedelta(days=policy.short_day_offset) if long_slot else None
                if short_date is not None:
                    short_slot = dt.datetime(
                        short_date.year, short_date.month, short_date.day,
                        policy.short_hour, policy.short_minute, 0, tzinfo=tz,
                    )
                    if long_slot and short_slot <= long_slot:
                        short_slot += dt.timedelta(days=1)
                min_short_allowed = dt.datetime.now(tz) + dt.timedelta(minutes=MIN_SCHEDULE_LEAD_MINUTES)
                if short_slot is None or short_slot < min_short_allowed:
                    _, short_slot = compute_next_episode_slots(
                        policy,
                        start_date=next_start_date,
                        occupied_publish_times=occupied,
                    )
            else:
                long_slot, short_slot = compute_next_episode_slots(
                    policy,
                    start_date=next_start_date,
                    occupied_publish_times=occupied,
                )
                occupied.extend([long_slot, short_slot])
                next_start_date = long_slot.date() + dt.timedelta(days=policy.interval_days)

        ep_plan: dict[str, Any] = {
            "run_id": run_id,
            "run_dir": bundle["run_dir"],
            "brand": target_brand,
            "dry_run": dry_run,
            "tracks": {},
        }

        if dry_run:
            if need_long:
                ep_plan["tracks"]["long"] = {
                    "action": "skip_already_uploaded" if (existing_long and existing_long.get("video_id")) else "upload",
                    "existing_video_id": (existing_long or {}).get("video_id"),
                    "video_path": str(bundle["long"]["video_path"]),
                    "size_mb": bundle["long"]["size_mb"],
                    "title": bundle["long"]["title"],
                    "title_chars": len(bundle["long"]["title"]),
                    "description_chars": len(bundle["long"]["description"]),
                    "tags_count": len(bundle["long"]["tags"]),
                    "srt_path": str(bundle["long"]["srt_path"]) if (upload_captions and bundle["long"]["srt_path"]) else None,
                    "thumbnail_path": str(bundle["long"]["thumbnail_path"]) if (upload_thumbnail and bundle["long"]["thumbnail_path"]) else None,
                    "thumbnail_kb": bundle["long"].get("thumbnail_kb", 0.0),
                    "privacy_status": "private",
                    "publish_at_taipei": long_slot.isoformat(timespec="seconds") if long_slot else None,
                    "publish_at_utc": long_slot.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if long_slot else None,
                }
            if need_short:
                ep_plan["tracks"]["short"] = {
                    "action": "skip_already_uploaded" if (existing_short and existing_short.get("video_id")) else "upload",
                    "existing_video_id": (existing_short or {}).get("video_id"),
                    "video_path": str(bundle["short"]["video_path"]),
                    "size_mb": bundle["short"]["size_mb"],
                    "title": bundle["short"]["title"],
                    "title_chars": len(bundle["short"]["title"]),
                    "description_chars": len(bundle["short"]["description"]),
                    "tags_count": len(bundle["short"]["tags"]),
                    "srt_path": str(bundle["short"]["srt_path"]) if (upload_captions and bundle["short"]["srt_path"]) else None,
                    "privacy_status": "private",
                    "publish_at_taipei": short_slot.isoformat(timespec="seconds") if short_slot else None,
                    "publish_at_utc": short_slot.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if short_slot else None,
                }
            results.append(ep_plan)
            continue

        assert youtube is not None
        ep_ledger["run_dir"] = bundle["run_dir"]

        # 1. Long Video FIRST so Short description can link straight to `https://youtu.be/<long_id>`
        long_video_id: str | None = (existing_long or {}).get("video_id")
        if need_long:
            if existing_long and existing_long.get("video_id"):
                print(f"[YouTube] {run_id} LONG already uploaded ({existing_long['video_id']}), skipping video upload.", flush=True)
                long_rec = dict(existing_long)
            else:
                _ensure_quota_available(settings, QUOTA_VIDEO_INSERT, f"{run_id}/long", enforce=enforce_quota_guard)
                print(
                    f"[YouTube] Uploading {run_id} LONG ({bundle['long']['size_mb']} MB) "
                    f"-> publishAt={long_slot.isoformat(timespec='seconds') if long_slot else 'PRIVATE_DRAFT'}",
                    flush=True,
                )
                try:
                    long_rec = _upload_video_track(
                        youtube,
                        video_path=bundle["long"]["video_path"],
                        title=bundle["long"]["title"],
                        description=bundle["long"]["description"],
                        tags=bundle["long"]["tags"],
                        settings=settings,
                        publish_at_local=long_slot,
                        label=f"{run_id}/long",
                    )
                except Exception as up_exc:
                    if _is_quota_http_error(up_exc):
                        q_ex = record_quota_usage(settings, QUOTA_VIDEO_INSERT, f"{run_id}/long_quota_hit", mark_exhausted=True)
                        raise QuotaExceededError(
                            f"YouTube API quota exceeded during {run_id}/long: {up_exc}",
                            reset_at_taipei=q_ex["next_reset_taipei"],
                            used_units=q_ex["used_units"],
                            limit_units=q_ex["limit_units"],
                        ) from up_exc
                    raise
                record_quota_usage(settings, QUOTA_VIDEO_INSERT, f"videos.insert:{run_id}/long")
                long_video_id = long_rec["video_id"]
                ep_ledger["long"] = long_rec
                ledger.setdefault("episodes", {})[run_id] = ep_ledger
                save_schedule_ledger(settings, ledger)

            # 1b. Upload 16:9 Custom Thumbnail via `thumbnails.set` (+50 units, non-fatal if phone verification pending)
            if (
                upload_thumbnail
                and bundle["long"].get("thumbnail_path")
                and long_rec.get("thumbnail_status") != "uploaded"
            ):
                try:
                    _ensure_quota_available(settings, QUOTA_THUMBNAIL_SET, f"{run_id}/thumbnail", enforce=enforce_quota_guard)
                    th_res = _upload_video_thumbnail(
                        youtube,
                        video_id=long_rec["video_id"],
                        thumbnail_path=Path(bundle["long"]["thumbnail_path"]),
                    )
                    record_quota_usage(settings, QUOTA_THUMBNAIL_SET, f"thumbnails.set:{run_id}")
                    long_rec["thumbnail_status"] = "uploaded"
                    long_rec["thumbnail_file"] = th_res["thumbnail_file"]
                    if th_res.get("thumbnail_url"):
                        long_rec["thumbnail_url"] = th_res["thumbnail_url"]
                except QuotaExceededError:
                    raise
                except Exception as th_exc:
                    if _is_quota_http_error(th_exc):
                        q_ex = record_quota_usage(settings, QUOTA_THUMBNAIL_SET, f"{run_id}/thumb_quota_hit", mark_exhausted=True)
                        raise QuotaExceededError(
                            f"YouTube API quota exceeded during {run_id}/thumbnail: {th_exc}",
                            reset_at_taipei=q_ex["next_reset_taipei"],
                            used_units=q_ex["used_units"],
                            limit_units=q_ex["limit_units"],
                        ) from th_exc
                    long_rec["thumbnail_status"] = f"failed: {th_exc}"
                    print(f"  [WARN] {run_id} LONG thumbnail upload failed (video is safe): {th_exc}", flush=True)
                ep_ledger["long"] = long_rec
                ledger.setdefault("episodes", {})[run_id] = ep_ledger
                save_schedule_ledger(settings, ledger)

            if upload_captions and bundle["long"]["srt_path"] and not long_rec.get("caption_id"):
                try:
                    _ensure_quota_available(settings, QUOTA_CAPTION_INSERT, f"{run_id}/long_caption", enforce=enforce_quota_guard)
                    cap = _upload_srt_caption(
                        youtube,
                        video_id=long_rec["video_id"],
                        srt_path=bundle["long"]["srt_path"],
                        language=settings.default_language,
                    )
                    record_quota_usage(settings, QUOTA_CAPTION_INSERT, f"captions.insert:{run_id}/long")
                    long_rec["caption_id"] = cap["caption_id"]
                    long_rec["caption_status"] = "uploaded"
                except QuotaExceededError:
                    raise
                except Exception as cap_exc:
                    if _is_quota_http_error(cap_exc):
                        q_ex = record_quota_usage(settings, QUOTA_CAPTION_INSERT, f"{run_id}/long_cap_quota_hit", mark_exhausted=True)
                        raise QuotaExceededError(
                            f"YouTube API quota exceeded during {run_id}/long caption: {cap_exc}",
                            reset_at_taipei=q_ex["next_reset_taipei"],
                            used_units=q_ex["used_units"],
                            limit_units=q_ex["limit_units"],
                        ) from cap_exc
                    long_rec["caption_status"] = f"failed: {cap_exc}"
                    print(f"  [WARN] {run_id} LONG caption upload failed (video is safe): {cap_exc}", flush=True)
                ep_ledger["long"] = long_rec
                ledger.setdefault("episodes", {})[run_id] = ep_ledger
                save_schedule_ledger(settings, ledger)

            ep_plan["tracks"]["long"] = long_rec

        # 2. Short Video SECOND (with direct link to Long video in description)
        if need_short:
            if existing_short and existing_short.get("video_id"):
                print(f"[YouTube] {run_id} SHORT already uploaded ({existing_short['video_id']}), skipping video upload.", flush=True)
                short_rec = dict(existing_short)
            else:
                _ensure_quota_available(settings, QUOTA_VIDEO_INSERT, f"{run_id}/short", enforce=enforce_quota_guard)
                short_desc = inject_long_url_into_short_description(
                    bundle["short"]["description"],
                    long_video_id=long_video_id,
                )
                print(
                    f"[YouTube] Uploading {run_id} SHORT ({bundle['short']['size_mb']} MB) "
                    f"-> publishAt={short_slot.isoformat(timespec='seconds') if short_slot else 'PRIVATE_DRAFT'}",
                    flush=True,
                )
                try:
                    short_rec = _upload_video_track(
                        youtube,
                        video_path=bundle["short"]["video_path"],
                        title=bundle["short"]["title"],
                        description=short_desc,
                        tags=bundle["short"]["tags"],
                        settings=settings,
                        publish_at_local=short_slot,
                        label=f"{run_id}/short",
                    )
                except Exception as up_exc:
                    if _is_quota_http_error(up_exc):
                        q_ex = record_quota_usage(settings, QUOTA_VIDEO_INSERT, f"{run_id}/short_quota_hit", mark_exhausted=True)
                        raise QuotaExceededError(
                            f"YouTube API quota exceeded during {run_id}/short: {up_exc}",
                            reset_at_taipei=q_ex["next_reset_taipei"],
                            used_units=q_ex["used_units"],
                            limit_units=q_ex["limit_units"],
                        ) from up_exc
                    raise
                record_quota_usage(settings, QUOTA_VIDEO_INSERT, f"videos.insert:{run_id}/short")
                ep_ledger["short"] = short_rec
                ledger.setdefault("episodes", {})[run_id] = ep_ledger
                save_schedule_ledger(settings, ledger)

            if upload_captions and bundle["short"]["srt_path"] and not short_rec.get("caption_id"):
                try:
                    _ensure_quota_available(settings, QUOTA_CAPTION_INSERT, f"{run_id}/short_caption", enforce=enforce_quota_guard)
                    cap = _upload_srt_caption(
                        youtube,
                        video_id=short_rec["video_id"],
                        srt_path=bundle["short"]["srt_path"],
                        language=settings.default_language,
                    )
                    record_quota_usage(settings, QUOTA_CAPTION_INSERT, f"captions.insert:{run_id}/short")
                    short_rec["caption_id"] = cap["caption_id"]
                    short_rec["caption_status"] = "uploaded"
                except QuotaExceededError:
                    raise
                except Exception as cap_exc:
                    if _is_quota_http_error(cap_exc):
                        q_ex = record_quota_usage(settings, QUOTA_CAPTION_INSERT, f"{run_id}/short_cap_quota_hit", mark_exhausted=True)
                        raise QuotaExceededError(
                            f"YouTube API quota exceeded during {run_id}/short caption: {cap_exc}",
                            reset_at_taipei=q_ex["next_reset_taipei"],
                            used_units=q_ex["used_units"],
                            limit_units=q_ex["limit_units"],
                        ) from cap_exc
                    short_rec["caption_status"] = f"failed: {cap_exc}"
                    print(f"  [WARN] {run_id} SHORT caption upload failed (video is safe): {cap_exc}", flush=True)
                ep_ledger["short"] = short_rec
                ledger.setdefault("episodes", {})[run_id] = ep_ledger
                save_schedule_ledger(settings, ledger)

            ep_plan["tracks"]["short"] = short_rec

        # Persist episode-local upload receipt too
        try:
            (Path(bundle["run_dir"]) / "07_youtube_upload.json").write_text(
                json.dumps(ep_ledger, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        results.append(ep_plan)

    return {
        "ok": True,
        "brand": target_brand,
        "channel_name": settings.channel_name,
        "expected_handle": settings.expected_handle,
        "channel": channel_info,
        "dry_run": dry_run,
        "quota": load_quota_usage(settings),
        "schedule_policy": {
            "timezone": policy.timezone,
            "interval_days": policy.interval_days,
            "preferred_weekday": policy.preferred_weekday,
            "max_scheduled_buffer": policy.max_scheduled_buffer,
            "long_time": f"{policy.long_hour:02d}:{policy.long_minute:02d}",
            "short_time": f"{policy.short_hour:02d}:{policy.short_minute:02d}",
        },
        "episodes": results,
    }


def count_unpublished_buffer_episodes(
    brand: str | None = None,
    *,
    now: dt.datetime | None = None,
    max_buffer_override: int | None = None,
) -> dict[str, Any]:
    """Count future scheduled + queued unpublished episodes so weekly production stays fresh."""
    bid = resolve_brand_id(brand)
    settings = get_brand_youtube_settings(bid)
    tz = ZoneInfo(settings.schedule.timezone)
    ref_now = now.astimezone(tz) if now is not None else dt.datetime.now(tz)

    ledger = load_schedule_ledger(settings)
    scheduled_future: list[tuple[dt.datetime, str]] = []
    for run_id, ep_rec in (ledger.get("episodes") or {}).items():
        if not isinstance(ep_rec, dict):
            continue
        long_rec = ep_rec.get("long") or {}
        pub = _parse_iso_dt(long_rec.get("publish_at_taipei") or long_rec.get("publish_at_utc"), tz)
        if pub is not None and pub > ref_now:
            scheduled_future.append((pub, str(run_id)))
    scheduled_future.sort(key=lambda t: t[0])
    scheduled_ids = [rid for _, rid in scheduled_future]

    queued_ids: list[str] = []
    if settings.queue_path.is_file():
        try:
            q_data = json.loads(settings.queue_path.read_text(encoding="utf-8"))
            for item in q_data.get("items") or []:
                st = str(item.get("status") or "")
                rid = str(item.get("run_id") or "")
                if rid and st in ("pending", "retry_wait", "quota_deferred", "uploading") and rid not in scheduled_ids:
                    queued_ids.append(rid)
        except Exception:
            pass

    total_buffered = len(scheduled_ids) + len(queued_ids)
    max_buf = (
        max(0, int(max_buffer_override))
        if max_buffer_override is not None
        else settings.schedule.max_scheduled_buffer
    )
    should_produce = True if max_buf == 0 else (total_buffered < max_buf)
    latest_pub = scheduled_future[-1][0].isoformat(timespec="seconds") if scheduled_future else None
    return {
        "brand": bid,
        "interval_days": settings.schedule.interval_days,
        "preferred_weekday": settings.schedule.preferred_weekday,
        "scheduled_future_ids": scheduled_ids,
        "queued_pending_ids": queued_ids,
        "buffered_episodes": total_buffered,
        "max_scheduled_buffer": max_buf,
        "should_produce": should_produce,
        "latest_scheduled_publish_at_taipei": latest_pub,
    }


def reschedule_unpublished_episodes(
    brand: str | None = None,
    *,
    start_date: dt.date,
    interval_days: int | None = None,
    dry_run: bool = False,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Reschedule already-uploaded future private episodes on YouTube to align with reference cadence."""
    bid = resolve_brand_id(brand)
    settings = get_brand_youtube_settings(bid)
    tz = ZoneInfo(settings.schedule.timezone)
    ref_now = now.astimezone(tz) if now is not None else dt.datetime.now(tz)
    step_days = max(1, int(interval_days)) if interval_days is not None else settings.schedule.interval_days

    ledger = load_schedule_ledger(settings)
    future_eps: list[tuple[dt.datetime, str, dict[str, Any]]] = []
    for run_id, ep_rec in (ledger.get("episodes") or {}).items():
        if not isinstance(ep_rec, dict):
            continue
        long_rec = ep_rec.get("long") or {}
        pub = _parse_iso_dt(long_rec.get("publish_at_taipei") or long_rec.get("publish_at_utc"), tz)
        if pub is not None and pub > ref_now and long_rec.get("video_id"):
            future_eps.append((pub, str(run_id), ep_rec))
    future_eps.sort(key=lambda t: (t[0], t[1]))

    plan_rows: list[dict[str, Any]] = []
    cur_date = start_date
    for _old_pub, run_id, ep_rec in future_eps:
        long_dt = dt.datetime(
            cur_date.year,
            cur_date.month,
            cur_date.day,
            settings.schedule.long_hour,
            settings.schedule.long_minute,
            0,
            tzinfo=tz,
        )
        s_date = cur_date + dt.timedelta(days=settings.schedule.short_day_offset)
        short_dt = dt.datetime(
            s_date.year,
            s_date.month,
            s_date.day,
            settings.schedule.short_hour,
            settings.schedule.short_minute,
            0,
            tzinfo=tz,
        )
        if short_dt <= long_dt:
            short_dt += dt.timedelta(days=1)
        plan_rows.append(
            {
                "run_id": run_id,
                "ep_rec": ep_rec,
                "long_dt": long_dt,
                "short_dt": short_dt,
            }
        )
        cur_date += dt.timedelta(days=step_days)

    if dry_run or not plan_rows:
        return {
            "ok": True,
            "brand": bid,
            "dry_run": dry_run,
            "interval_days": step_days,
            "episodes": [
                {
                    "run_id": r["run_id"],
                    "long_video_id": (r["ep_rec"].get("long") or {}).get("video_id"),
                    "short_video_id": (r["ep_rec"].get("short") or {}).get("video_id"),
                    "old_long_publish_at": (r["ep_rec"].get("long") or {}).get("publish_at_taipei"),
                    "new_long_publish_at": r["long_dt"].isoformat(timespec="seconds"),
                    "new_short_publish_at": r["short_dt"].isoformat(timespec="seconds"),
                }
                for r in plan_rows
            ],
        }

    total_tracks = sum(
        (1 if (r["ep_rec"].get("long") or {}).get("video_id") else 0)
        + (1 if (r["ep_rec"].get("short") or {}).get("video_id") else 0)
        for r in plan_rows
    )
    _ensure_quota_available(settings, total_tracks * QUOTA_VIDEO_UPDATE, f"reschedule:{len(plan_rows)}_eps")
    youtube, _ = _load_youtube_service_and_verify(settings)

    q_data: dict[str, Any] | None = None
    if settings.queue_path.is_file():
        try:
            q_data = json.loads(settings.queue_path.read_text(encoding="utf-8"))
        except Exception:
            q_data = None

    updated_out: list[dict[str, Any]] = []
    for row in plan_rows:
        run_id = row["run_id"]
        ep_rec = row["ep_rec"]
        ep_summary: dict[str, Any] = {"run_id": run_id, "tracks": {}}
        for track_name, target_dt in (("long", row["long_dt"]), ("short", row["short_dt"])):
            t_rec = ep_rec.get(track_name)
            if not isinstance(t_rec, dict) or not t_rec.get("video_id"):
                continue
            vid = str(t_rec["video_id"])
            utc_iso = target_dt.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            tw_iso = target_dt.isoformat(timespec="seconds")
            body = {
                "id": vid,
                "status": {
                    "privacyStatus": "private",
                    "publishAt": utc_iso,
                    "selfDeclaredMadeForKids": settings.made_for_kids,
                },
            }
            youtube.videos().update(part="status", body=body).execute()
            record_quota_usage(settings, QUOTA_VIDEO_UPDATE, f"videos.update:{run_id}/{track_name}")
            old_tw = t_rec.get("publish_at_taipei")
            t_rec["privacy_status"] = "private"
            t_rec["publish_at_taipei"] = tw_iso
            t_rec["publish_at_utc"] = utc_iso
            ep_summary["tracks"][track_name] = {
                "video_id": vid,
                "old_publish_at_taipei": old_tw,
                "new_publish_at_taipei": tw_iso,
                "new_publish_at_utc": utc_iso,
            }

        save_schedule_ledger(settings, ledger)
        run_dir_raw = ep_rec.get("run_dir")
        if run_dir_raw:
            receipt = Path(str(run_dir_raw)) / "07_youtube_upload.json"
            try:
                receipt.write_text(json.dumps(ep_rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        if q_data and isinstance(q_data.get("items"), list):
            for q_it in q_data["items"]:
                if q_it.get("run_id") == run_id and isinstance(q_it.get("result"), dict):
                    res_tracks = q_it["result"].setdefault("tracks", {})
                    for tn in ("long", "short"):
                        if tn in ep_rec and isinstance(ep_rec[tn], dict):
                            res_tracks[tn] = dict(ep_rec[tn])
        updated_out.append(ep_summary)

    if q_data is not None:
        q_data["updated_at"] = dt.datetime.now(tz).isoformat(timespec="seconds")
        _write_private_json(settings.queue_path, q_data)

    return {
        "ok": True,
        "brand": bid,
        "dry_run": False,
        "interval_days": step_days,
        "quota": load_quota_usage(settings),
        "episodes": updated_out,
    }
