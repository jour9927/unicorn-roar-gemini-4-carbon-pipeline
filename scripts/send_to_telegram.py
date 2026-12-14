#!/usr/bin/env python3
"""Telegram Delivery Helper for 獨角獸那麼叫 (@unicorn-roar) V2 Unattended Pipeline."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unicorn_roar.config import (
    B850_REPO_DIR,
    get_b850_ssh_cmd,
    is_b850_host,
    load_project_env,
)


def _ensure_tg_stream_copy(mp4_path: Path, out_name: str, scale_wh: str, max_kbps: int, max_mb: float = 46.0) -> Path:
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    if size_mb <= max_mb:
        return mp4_path
    out = mp4_path.parent / out_name
    if out.exists() and out.stat().st_mtime >= mp4_path.stat().st_mtime and (out.stat().st_size / (1024 * 1024)) <= max_mb:
        return out
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            f"scale={scale_wh}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "25",
            "-maxrate",
            f"{max_kbps}k",
            "-bufsize",
            f"{max_kbps * 2}k",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def _build_1080p_master_excerpt(long_mp4: Path, dur_sec: int = 75, max_mb: float = 45.0) -> Path:
    out = long_mp4.parent / f"tg_long_1080p_master_{dur_sec}s.mp4"
    if out.exists() and out.stat().st_mtime >= long_mp4.stat().st_mtime and (out.stat().st_size / (1024 * 1024)) <= max_mb:
        return out
    for v_kbps, crf in ((3000, "21"), (2200, "24"), (1500, "27")):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                "0",
                "-t",
                str(dur_sec),
                "-i",
                str(long_mp4),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                crf,
                "-maxrate",
                f"{v_kbps}k",
                "-bufsize",
                f"{v_kbps * 2}k",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )
        if out.exists() and (out.stat().st_size / (1024 * 1024)) <= max_mb:
            return out
    return out


def _post_video_with_retry(
    base_url: str,
    video_path: Path,
    data: dict[str, str],
    max_attempts: int = 4,
) -> dict:
    import time

    last_exc: Exception | None = None
    timeout = httpx.Timeout(360.0, connect=30.0)
    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=timeout) as client, video_path.open("rb") as fh:
                resp = client.post(
                    f"{base_url}/sendVideo",
                    data=data,
                    files={"video": (video_path.name, fh, "video/mp4")},
                )
                resp.raise_for_status()
                return resp.json()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            wait_s = min(15, 3 * attempt)
            print(f"[Telegram] Retry {attempt}/{max_attempts} for {video_path.name} after {exc} (sleep {wait_s}s)...", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def send_run_to_telegram(run_dir: Path, chat_id: str, token: str) -> dict:
    summary = json.loads((run_dir / "06_run_summary.json").read_text(encoding="utf-8"))
    ch_tag = f"【{summary['channel_name']}】" if summary.get("channel_name") and summary.get("brand") not in (None, "unicorn_roar") else ""
    long_mp4 = Path(summary["outputs"]["long_video_path"])
    short_mp4 = Path(summary["outputs"]["short_video_path"])
    long_probe = summary["verification"]["long_probe"]
    short_probe = summary["verification"]["short_probe"]

    tg_master_75s = _build_1080p_master_excerpt(long_mp4, dur_sec=75)
    tg_long = _ensure_tg_stream_copy(long_mp4, "tg_long_full_stream_720p.mp4", "1280:720", max_kbps=330)
    tg_short = _ensure_tg_stream_copy(short_mp4, "tg_short_stream_1080x1920.mp4", "1080:1920", max_kbps=2200)
    base_url = f"https://api.telegram.org/bot{token}"
    sent_ids = []

    r0 = _post_video_with_retry(
        base_url,
        tg_master_75s,
        {
            "chat_id": chat_id,
            "caption": (
                f"🎧{ch_tag}【V4 配音精修＋Gemini 4 Hydrogen｜1080p 無損音質前 75 秒試聽】\n"
                f"{summary['long_title']}\n"
                f"• 音訊：192kbps AAC｜台灣語境正音（零中式英文數字／零破音字）＋原聲抑揚頓挫＋輕撥弦配樂"
            ),
            "width": "1920",
            "height": "1080",
            "duration": "75",
            "supports_streaming": "true",
        },
    )
    sent_ids.append(("long_1080p_75s", r0.get("ok"), r0.get("result", {}).get("message_id")))

    r1 = _post_video_with_retry(
        base_url,
        tg_long,
        {
            "chat_id": chat_id,
            "caption": (
                f"🎬{ch_tag}【V4 完整正片｜{long_probe['duration_min']} 分鐘｜Gemini 4 Hydrogen】\n"
                f"{summary['long_title']}\n"
                f"• 字數：{summary['long_cjk_chars']} 字｜{summary.get('long_scene_count', 57)} 場景｜160kbps 高音質串流版"
            ),
            "width": "1280",
            "height": "720",
            "duration": str(int(round(long_probe["duration_sec"]))),
            "supports_streaming": "true",
        },
    )
    sent_ids.append(("long_full", r1.get("ok"), r1.get("result", {}).get("message_id")))

    r2 = _post_video_with_retry(
        base_url,
        tg_short,
        {
            "chat_id": chat_id,
            "caption": (
                f"📱{ch_tag}【V4 對應導流 Short｜1080x1920 ({short_probe['duration_sec']}s)｜Gemini 4 Hydrogen】\n"
                f"{summary['short_title']}"
            ),
            "width": "1080",
            "height": "1920",
            "duration": str(int(round(short_probe["duration_sec"]))),
            "supports_streaming": "true",
        },
    )
    sent_ids.append(("short_1080x1920", r2.get("ok"), r2.get("result", {}).get("message_id")))

    return {"ok": all(x[1] for x in sent_ids), "sent": sent_ids}


def verify_telegram_credentials(token: str) -> dict:
    """Safe read-only Bot API verification via `/getMe` (NEVER calls `/getUpdates`)."""
    with httpx.Client(timeout=20.0) as client:
        r = client.get(f"https://api.telegram.org/bot{token}/getMe")
        r.raise_for_status()
        data = r.json()
    bot = data.get("result") or {}
    return {
        "ok": bool(data.get("ok")),
        "bot_id": bot.get("id"),
        "bot_username": bot.get("username"),
        "host": "b850" if is_b850_host() else "local",
    }


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Send a rendered Unicorn Roar episode to Telegram (B850M Primary).")
    parser.add_argument("--run-dir", type=Path, required=False)
    parser.add_argument("--chat-id", default=os.environ.get("TELEGRAM_CHAT_ID", "542571922"))
    parser.add_argument("--verify-only", action="store_true", help="Read-only /getMe credential check (never calls getUpdates)")
    parser.add_argument("--local", action="store_true", help="Run on current host instead of dispatching to B850M")
    args = parser.parse_args()

    force_local = bool(args.local) or os.environ.get("UNICORN_FORCE_LOCAL", "").strip() == "1"
    if not is_b850_host() and not force_local:
        fwd_parts = [".venv/bin/python", "scripts/send_to_telegram.py", "--local"]
        if args.verify_only:
            fwd_parts.append("--verify-only")
        if args.run_dir:
            rel = str(args.run_dir)
            try:
                rel = str(args.run_dir.resolve().relative_to(REPO_ROOT.resolve()))
            except Exception:
                pass
            fwd_parts += ["--run-dir", rel]
        if args.chat_id:
            fwd_parts += ["--chat-id", str(args.chat_id)]
        remote_cmd = (
            f"export PATH=\"$HOME/.local/bin:$PATH\" && "
            f"cd {shlex.quote(B850_REPO_DIR)} && "
            + " ".join(shlex.quote(x) for x in fwd_parts)
        )
        cp = subprocess.run([*get_b850_ssh_cmd(), remote_cmd])
        raise SystemExit(cp.returncode)

    token = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("FIVERR_TG_BOT_TOKEN")
    if not token:
        raise SystemExit(
            "Missing TELEGRAM_BOT_TOKEN or FIVERR_TG_BOT_TOKEN (checked env, ~/.config/unicorn-roar/env, and .env)."
        )

    if args.verify_only:
        res = verify_telegram_credentials(token)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if not args.run_dir:
        raise SystemExit("--run-dir is required unless --verify-only is specified.")

    res = send_run_to_telegram(args.run_dir, args.chat_id, token)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
