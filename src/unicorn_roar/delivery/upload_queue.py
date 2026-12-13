"""Daily Quota-Protected YouTube Upload Queue, Auto-Retry & Telegram Status/Alert System.

Features:
- Per-brand flock-protected persistent upload queue under
  `~/.config/unicorn-roar/youtube/<brand>/upload_queue.json`.
- Respects YouTube Data API v3 daily Pacific Time (`America/Los_Angeles`) quota budget
  (default 9,000/10,000 units/day; ~4,055 units per full episode).
- Automatically defers items to next Pacific Time midnight (`00:05 PT`) when daily quota
  is reached, and retries transient errors with exponential backoff (`15m -> 240m`).
- Sends concise, deduplicated Telegram status reports (with 16:9 thumbnail preview) and
  actionable failure/quota alerts via `/sendMessage` & `/sendPhoto` (NEVER `/getUpdates`).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator
from zoneinfo import ZoneInfo

import httpx

from unicorn_roar.config import load_project_env, resolve_brand_id
from unicorn_roar.delivery.youtube_uploader import (
    BrandYouTubeSettings,
    QuotaExceededError,
    _ensure_private_dir,
    _write_private_json,
    get_brand_youtube_settings,
    load_episode_upload_bundle,
    load_quota_usage,
    plan_or_upload_episodes,
)

MAX_RETRY_ATTEMPTS = 8
BACKOFF_MINUTES = (15, 30, 60, 120, 180, 240, 240, 240)

_FATAL_ERROR_MARKERS = (
    "token missing",
    "no refresh_token",
    "invalid_grant",
    "channel identity guard tripped",
    "channel handle guard tripped",
    "client_secret.json not found",
    "missing long mp4",
    "missing short mp4",
)


def _now_local(settings: BrandYouTubeSettings) -> dt.datetime:
    return dt.datetime.now(ZoneInfo(settings.schedule.timezone))


def _parse_dt(raw: str | None, tz: ZoneInfo) -> dt.datetime | None:
    if not raw:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(raw).strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=tz)
        return parsed.astimezone(tz)
    except ValueError:
        return None


@contextlib.contextmanager
def _brand_queue_lock(settings: BrandYouTubeSettings) -> Iterator[None]:
    _ensure_private_dir(settings.config_dir)
    lock_file = settings.config_dir / ".upload_queue.lock"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _load_queue_unlocked(settings: BrandYouTubeSettings) -> dict[str, Any]:
    if settings.queue_path.is_file():
        try:
            data = json.loads(settings.queue_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return data
        except Exception:
            pass
    return {
        "brand": settings.brand,
        "channel_name": settings.channel_name,
        "items": [],
        "updated_at": None,
    }


def _save_queue_unlocked(settings: BrandYouTubeSettings, queue: dict[str, Any]) -> None:
    queue["brand"] = settings.brand
    queue["channel_name"] = settings.channel_name
    queue["updated_at"] = _now_local(settings).isoformat(timespec="seconds")
    _write_private_json(settings.queue_path, queue)


def _is_fatal_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    msg = str(exc or "").lower()
    return any(m in msg for m in _FATAL_ERROR_MARKERS)


def send_telegram_notification(
    text: str,
    *,
    photo_path: Path | None = None,
    chat_id: str | None = None,
) -> dict[str, Any]:
    """Send a status digest or failure alert to Telegram (`/sendMessage` / `/sendPhoto` ONLY)."""
    load_project_env()
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("FIVERR_TG_BOT_TOKEN")
    cid = str(chat_id or os.environ.get("TELEGRAM_CHAT_ID") or "542571922")
    if not token:
        return {"ok": False, "skipped": True, "reason": "missing_telegram_token"}

    base = f"https://api.telegram.org/bot{token}"
    try:
        with httpx.Client(timeout=30.0) as client:
            if photo_path is not None and photo_path.is_file() and photo_path.stat().st_size < 9_500_000 and len(text) <= 980:
                with photo_path.open("rb") as fh:
                    resp = client.post(
                        f"{base}/sendPhoto",
                        data={"chat_id": cid, "caption": text},
                        files={"photo": (photo_path.name, fh, "image/jpeg")},
                    ).json()
                if resp.get("ok"):
                    return {"ok": True, "method": "sendPhoto", "message_id": (resp.get("result") or {}).get("message_id")}
            resp = client.post(
                f"{base}/sendMessage",
                data={
                    "chat_id": cid,
                    "text": text[:3900],
                    "disable_web_page_preview": "true",
                },
            ).json()
            return {
                "ok": bool(resp.get("ok")),
                "method": "sendMessage",
                "message_id": (resp.get("result") or {}).get("message_id"),
                "description": resp.get("description"),
            }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def send_production_alert(
    title: str,
    body: str,
    *,
    level: str = "info",
    brand: str | None = None,
    photo_path: Path | None = None,
) -> dict[str, Any]:
    icon = {"info": "📢", "ok": "✅", "warn": "⚠️", "error": "🚨"}.get(level.lower(), "📢")
    ch_label = ""
    if brand:
        try:
            s = get_brand_youtube_settings(brand)
            ch_label = f"【{s.channel_name} {s.expected_handle}】"
        except Exception:
            ch_label = f"【{brand}】"
    msg = f"{icon}{ch_label} {title}\n{body}".strip()
    return send_telegram_notification(msg, photo_path=photo_path)


def enqueue_episode_upload(
    run_dir: Path,
    *,
    brand: str | None = None,
    private_only: bool = False,
    only_track: str = "both",
    start_date: str | None = None,
    skip_captions: bool = False,
    skip_thumbnail: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Add an episode run to the brand's quota-protected upload queue (idempotent by run_id)."""
    bundle = load_episode_upload_bundle(run_dir, brand=brand, auto_generate_thumbnail=not skip_thumbnail)
    bid = resolve_brand_id(brand or bundle["brand"])
    settings = get_brand_youtube_settings(bid)
    run_id = bundle["run_id"]
    now_iso = _now_local(settings).isoformat(timespec="seconds")

    with _brand_queue_lock(settings):
        q = _load_queue_unlocked(settings)
        existing = next((it for it in q["items"] if it.get("run_id") == run_id), None)
        if existing is not None:
            if existing.get("status") == "completed" and not force:
                return {"ok": True, "action": "already_completed", "brand": bid, "item": existing}
            existing["run_dir"] = bundle["run_dir"]
            existing["long_title"] = bundle["long"]["title"]
            existing["short_title"] = bundle["short"]["title"]
            existing["thumbnail_path"] = str(bundle["long"]["thumbnail_path"]) if bundle["long"].get("thumbnail_path") else None
            existing["private_only"] = bool(private_only)
            existing["only_track"] = only_track
            existing["start_date"] = start_date
            existing["skip_captions"] = bool(skip_captions)
            existing["skip_thumbnail"] = bool(skip_thumbnail)
            existing["force"] = bool(force)
            if existing.get("status") in ("failed", "completed"):
                existing["status"] = "pending"
                existing["attempts"] = 0
                existing["next_attempt_at"] = now_iso
                existing["last_error"] = None
            existing["updated_at"] = now_iso
            _save_queue_unlocked(settings, q)
            return {"ok": True, "action": "updated", "brand": bid, "item": existing}

        item = {
            "run_id": run_id,
            "run_dir": bundle["run_dir"],
            "brand": bid,
            "long_title": bundle["long"]["title"],
            "short_title": bundle["short"]["title"],
            "thumbnail_path": str(bundle["long"]["thumbnail_path"]) if bundle["long"].get("thumbnail_path") else None,
            "status": "pending",
            "attempts": 0,
            "max_attempts": MAX_RETRY_ATTEMPTS,
            "private_only": bool(private_only),
            "only_track": only_track,
            "start_date": start_date,
            "skip_captions": bool(skip_captions),
            "skip_thumbnail": bool(skip_thumbnail),
            "force": bool(force),
            "enqueued_at": now_iso,
            "updated_at": now_iso,
            "next_attempt_at": now_iso,
            "last_error": None,
            "quota_notified_date": None,
            "result": None,
        }
        q["items"].append(item)
        _save_queue_unlocked(settings, q)
        return {"ok": True, "action": "enqueued", "brand": bid, "item": item}


def _format_success_digest(
    settings: BrandYouTubeSettings,
    item: dict[str, Any],
    upload_result: dict[str, Any],
) -> str:
    ep = (upload_result.get("episodes") or [{}])[0]
    tracks = ep.get("tracks") or {}
    long_t = tracks.get("long") or {}
    short_t = tracks.get("short") or {}
    quota = upload_result.get("quota") or load_quota_usage(settings)

    lines = [
        f"✅【{settings.channel_name} {settings.expected_handle}】YouTube 正式排程上架完成",
        f"• 批次：{item['run_id']}",
    ]
    if long_t:
        l_pub = long_t.get("publish_at_taipei") or "私人草稿"
        l_th = "✅" if long_t.get("thumbnail_status") == "uploaded" else f"⚠️({long_t.get('thumbnail_status') or '略過'})"
        l_cap = "✅" if long_t.get("caption_status") == "uploaded" else f"⚠️({long_t.get('caption_status') or '略過'})"
        lines.extend(
            [
                f"🎬 正片：{long_t.get('title', item.get('long_title', ''))}",
                f"   連結：{long_t.get('url', '')}",
                f"   排程：{l_pub}｜封面：{l_th}｜字幕：{l_cap}",
            ]
        )
    if short_t:
        s_pub = short_t.get("publish_at_taipei") or "私人草稿"
        s_cap = "✅" if short_t.get("caption_status") == "uploaded" else f"⚠️({short_t.get('caption_status') or '略過'})"
        lines.extend(
            [
                f"📱 Short：{short_t.get('title', item.get('short_title', ''))}",
                f"   連結：{short_t.get('url', '')}",
                f"   排程：{s_pub}｜字幕：{s_cap}",
            ]
        )
    lines.append(
        f"📊 今日 API 配額：{quota['used_units']}/{quota['limit_units']} units（剩餘 {quota['remaining_units']}）"
    )
    return "\n".join(lines)


def drain_upload_queue(
    brand: str,
    *,
    max_episodes: int | None = None,
    notify_telegram: bool = True,
    dry_run: bool = False,
    now: dt.datetime | None = None,
    uploader_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Process due items in `brand`'s upload queue with quota guard, backoff retry, and Telegram reports."""
    bid = resolve_brand_id(brand)
    settings = get_brand_youtube_settings(bid)
    if uploader_fn is None and not dry_run and not settings.token_path.is_file():
        return {
            "ok": True,
            "brand": bid,
            "dry_run": dry_run,
            "awaiting_oauth": True,
            "reason": f"Waiting for initial YouTube OAuth token at {settings.token_path}",
            "processed": [],
            "deferred": [],
            "failed": [],
            "skipped_not_due": 0,
            "quota": load_quota_usage(settings),
        }
    tz = ZoneInfo(settings.schedule.timezone)
    run_uploader = uploader_fn or plan_or_upload_episodes

    processed: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    skipped_not_due = 0

    with _brand_queue_lock(settings):
        q = _load_queue_unlocked(settings)
        ref_now = (now.astimezone(tz) if now is not None else _now_local(settings))
        count = 0

        for item in q["items"]:
            if max_episodes is not None and count >= max_episodes:
                break
            st = item.get("status")
            if st not in ("pending", "retry_wait", "quota_deferred"):
                continue

            due_at = _parse_dt(item.get("next_attempt_at"), tz)
            if due_at is not None and due_at > ref_now:
                skipped_not_due += 1
                continue

            count += 1
            item["status"] = "uploading"
            item["updated_at"] = ref_now.isoformat(timespec="seconds")
            _save_queue_unlocked(settings, q)

            parsed_start = dt.date.fromisoformat(item["start_date"]) if item.get("start_date") else None
            try:
                res = run_uploader(
                    run_dirs=[Path(item["run_dir"])],
                    brand=bid,
                    dry_run=dry_run,
                    private_only=bool(item.get("private_only", False)),
                    only_track=str(item.get("only_track") or "both"),
                    start_date=parsed_start,
                    skip_captions=bool(item.get("skip_captions", False)),
                    skip_thumbnail=bool(item.get("skip_thumbnail", False)),
                    enforce_quota_guard=True,
                    force=bool(item.get("force", False)),
                )
                if dry_run:
                    item["status"] = st
                    processed.append({"run_id": item["run_id"], "status": "dry_run_ok", "plan": res})
                    _save_queue_unlocked(settings, q)
                    continue

                item["status"] = "completed"
                item["completed_at"] = _now_local(settings).isoformat(timespec="seconds")
                item["updated_at"] = item["completed_at"]
                item["last_error"] = None
                item["result"] = (res.get("episodes") or [{}])[0]
                _save_queue_unlocked(settings, q)

                tg_res = None
                if notify_telegram:
                    thumb_p = Path(item["thumbnail_path"]) if item.get("thumbnail_path") else None
                    digest = _format_success_digest(settings, item, res)
                    tg_res = send_telegram_notification(digest, photo_path=thumb_p)
                processed.append(
                    {
                        "run_id": item["run_id"],
                        "status": "completed",
                        "result": item["result"],
                        "telegram": tg_res,
                    }
                )
            except QuotaExceededError as q_exc:
                item["status"] = "quota_deferred"
                item["next_attempt_at"] = q_exc.reset_at_taipei
                item["last_error"] = str(q_exc)
                item["updated_at"] = _now_local(settings).isoformat(timespec="seconds")
                today_key = _now_local(settings).date().isoformat()
                tg_res = None
                if notify_telegram and item.get("quota_notified_date") != today_key:
                    item["quota_notified_date"] = today_key
                    tg_res = send_production_alert(
                        "YouTube 每日 API 配額保護觸發（自動排隊續傳）",
                        (
                            f"• 集數：{item['run_id']} ({item.get('long_title', '')[:36]})\n"
                            f"• 配額：{q_exc.used_units}/{q_exc.limit_units} units\n"
                            f"• 預計自動續傳時間：{q_exc.reset_at_taipei}（太平洋時間午夜重置後）"
                        ),
                        level="warn",
                        brand=bid,
                    )
                _save_queue_unlocked(settings, q)
                deferred.append(
                    {
                        "run_id": item["run_id"],
                        "status": "quota_deferred",
                        "next_attempt_at": q_exc.reset_at_taipei,
                        "telegram": tg_res,
                    }
                )
                # Daily quota is exhausted for the whole brand; stop attempting further items this cycle.
                break
            except Exception as exc:
                attempts = int(item.get("attempts", 0)) + 1
                max_att = int(item.get("max_attempts", MAX_RETRY_ATTEMPTS))
                item["attempts"] = attempts
                item["last_error"] = str(exc)
                item["updated_at"] = _now_local(settings).isoformat(timespec="seconds")

                if _is_fatal_error(exc) or attempts >= max_att:
                    item["status"] = "failed"
                    _save_queue_unlocked(settings, q)
                    tg_res = None
                    if notify_telegram:
                        tg_res = send_production_alert(
                            f"YouTube 上傳失敗（已停止重試 {attempts}/{max_att}）",
                            (
                                f"• 集數：{item['run_id']}\n"
                                f"• 錯誤：{str(exc)[:600]}\n"
                                f"• 處置：排除原因後執行 `scripts/youtube_queue_worker.py retry-failed --brand {bid}`"
                            ),
                            level="error",
                            brand=bid,
                        )
                    failed.append({"run_id": item["run_id"], "status": "failed", "error": str(exc), "telegram": tg_res})
                else:
                    delay_min = BACKOFF_MINUTES[min(attempts - 1, len(BACKOFF_MINUTES) - 1)]
                    next_try = (ref_now + dt.timedelta(minutes=delay_min)).isoformat(timespec="seconds")
                    item["status"] = "retry_wait"
                    item["next_attempt_at"] = next_try
                    _save_queue_unlocked(settings, q)
                    tg_res = None
                    if notify_telegram and attempts in (1, 3, 5):
                        tg_res = send_production_alert(
                            f"YouTube 上傳暫時失敗，已排程自動重試 ({attempts}/{max_att})",
                            (
                                f"• 集數：{item['run_id']}\n"
                                f"• 下次自動重試：{next_try}（{delay_min} 分鐘後）\n"
                                f"• 原因：{str(exc)[:400]}"
                            ),
                            level="warn",
                            brand=bid,
                        )
                    deferred.append(
                        {
                            "run_id": item["run_id"],
                            "status": "retry_wait",
                            "attempts": attempts,
                            "next_attempt_at": next_try,
                            "telegram": tg_res,
                        }
                    )

        return {
            "ok": len(failed) == 0,
            "brand": bid,
            "dry_run": dry_run,
            "processed": processed,
            "deferred": deferred,
            "failed": failed,
            "skipped_not_due": skipped_not_due,
            "quota": load_quota_usage(settings),
        }


def retry_failed_items(brand: str, *, run_id: str | None = None) -> dict[str, Any]:
    """Reset `failed` or `retry_wait`/`quota_deferred` items back to immediate `pending`."""
    bid = resolve_brand_id(brand)
    settings = get_brand_youtube_settings(bid)
    now_iso = _now_local(settings).isoformat(timespec="seconds")
    reset_ids: list[str] = []

    with _brand_queue_lock(settings):
        q = _load_queue_unlocked(settings)
        for item in q["items"]:
            if run_id and item.get("run_id") != run_id:
                continue
            if item.get("status") in ("failed", "retry_wait", "quota_deferred"):
                item["status"] = "pending"
                item["attempts"] = 0
                item["next_attempt_at"] = now_iso
                item["updated_at"] = now_iso
                reset_ids.append(str(item.get("run_id")))
        _save_queue_unlocked(settings, q)
    return {"ok": True, "brand": bid, "reset_run_ids": reset_ids}


def get_queue_status(brand: str) -> dict[str, Any]:
    bid = resolve_brand_id(brand)
    settings = get_brand_youtube_settings(bid)
    q = _load_queue_unlocked(settings)
    counts: dict[str, int] = {}
    for it in q["items"]:
        st = str(it.get("status") or "unknown")
        counts[st] = counts.get(st, 0) + 1
    return {
        "brand": bid,
        "channel_name": settings.channel_name,
        "expected_handle": settings.expected_handle,
        "queue_path": str(settings.queue_path),
        "counts": counts,
        "quota": load_quota_usage(settings),
        "items": q["items"],
    }
