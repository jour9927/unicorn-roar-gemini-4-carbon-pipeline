#!/usr/bin/env python3
"""B850M Quota-Protected YouTube Upload Queue Worker & Telegram Alert CLI.

Examples:
  # Enqueue a rendered episode and drain immediately (respects daily PT quota):
  .venv/bin/python scripts/youtube_queue_worker.py enqueue --brand hedgehog_audit --run-dir runs/hedgehog_audit/ep_01 --drain

  # Drain pending/retryable/quota-deferred uploads (invoked by B850M systemd timer):
  .venv/bin/python scripts/youtube_queue_worker.py drain --brand hedgehog_audit

  # Inspect queue & daily PT quota budget:
  .venv/bin/python scripts/youtube_queue_worker.py status --brand hedgehog_audit

  # Reset failed items to retry immediately:
  .venv/bin/python scripts/youtube_queue_worker.py retry-failed --brand hedgehog_audit
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unicorn_roar.config import (
    B850_REPO_DIR,
    get_b850_ssh_cmd,
    is_b850_host,
    load_project_env,
    resolve_brand_id,
)
from unicorn_roar.delivery.upload_queue import (
    drain_upload_queue,
    enqueue_episode_upload,
    get_queue_status,
    retry_failed_items,
    send_production_alert,
)


def _to_repo_rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except Exception:
        return str(p)


def _dispatch_b850(forwarded_args: list[str]) -> int:
    quoted = " ".join(shlex.quote(x) for x in forwarded_args)
    remote_cmd = (
        f'export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 && '
        f"cd {shlex.quote(B850_REPO_DIR)} && "
        f".venv/bin/python -u scripts/youtube_queue_worker.py {quoted}"
    )
    return subprocess.run([*get_b850_ssh_cmd(), remote_cmd]).returncode


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    load_project_env()

    parser = argparse.ArgumentParser(description="YouTube 每日配額保護上傳佇列與 Telegram 告警工具（B850M 主控優先）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_enq = sub.add_parser("enqueue", help="將集數加入每日配額保護上傳佇列")
    p_enq.add_argument("--brand", default=None, help="品牌 ID（留空自動偵測）")
    p_enq.add_argument("--run-dir", type=Path, required=True, help="集數目錄")
    p_enq.add_argument("--private-only", action="store_true", help="僅上傳私人草稿")
    p_enq.add_argument("--only", choices=["both", "long", "short"], default="both")
    p_enq.add_argument("--start-date", type=str, default=None, help="指定起始排程日期 (YYYY-MM-DD)")
    p_enq.add_argument("--skip-captions", action="store_true")
    p_enq.add_argument("--skip-thumbnail", action="store_true")
    p_enq.add_argument("--force", action="store_true")
    p_enq.add_argument("--drain", action="store_true", help="加入佇列後立刻執行一次 drain")
    p_enq.add_argument("--no-telegram", action="store_true")
    p_enq.add_argument("--local", action="store_true")

    p_dr = sub.add_parser("drain", help="依配額預算與退避排程消化待上傳佇列")
    p_dr.add_argument("--brand", required=True, help="品牌 ID")
    p_dr.add_argument("--max-episodes", type=int, default=None, help="單次最多處理幾集")
    p_dr.add_argument("--dry-run", action="store_true")
    p_dr.add_argument("--no-telegram", action="store_true")
    p_dr.add_argument("--local", action="store_true")

    p_st = sub.add_parser("status", help="檢視佇列狀態與今日太平洋時間 API 配額")
    p_st.add_argument("--brand", required=True, help="品牌 ID")
    p_st.add_argument("--local", action="store_true")

    p_rf = sub.add_parser("retry-failed", help="將失敗或延遲的項目重置為立即重試")
    p_rf.add_argument("--brand", required=True, help="品牌 ID")
    p_rf.add_argument("--run-id", type=str, default=None)
    p_rf.add_argument("--drain", action="store_true")
    p_rf.add_argument("--no-telegram", action="store_true")
    p_rf.add_argument("--local", action="store_true")

    p_al = sub.add_parser("alert", help="透過專案 Bot 發送狀態或失敗告警至 Telegram")
    p_al.add_argument("--brand", default=None)
    p_al.add_argument("--level", choices=["info", "ok", "warn", "error"], default="info")
    p_al.add_argument("--title", required=True)
    p_al.add_argument("--body", required=True)
    p_al.add_argument("--photo", type=Path, default=None)
    p_al.add_argument("--local", action="store_true")

    args = parser.parse_args()
    force_local = bool(getattr(args, "local", False)) or os.environ.get("UNICORN_FORCE_LOCAL", "").strip() == "1"

    if not is_b850_host() and not force_local:
        fwd = [a for a in sys.argv[1:] if a != "--local"]
        if args.command == "enqueue" and args.run_dir:
            # Replace run-dir path with repo-relative path for B850
            new_fwd: list[str] = []
            skip_next = False
            for idx, tok in enumerate(fwd):
                if skip_next:
                    skip_next = False
                    continue
                if tok == "--run-dir" and idx + 1 < len(fwd):
                    new_fwd.extend(["--run-dir", _to_repo_rel(Path(fwd[idx + 1]))])
                    skip_next = True
                else:
                    new_fwd.append(tok)
            fwd = new_fwd
        fwd.append("--local")
        raise SystemExit(_dispatch_b850(fwd))

    if args.command == "enqueue":
        enq = enqueue_episode_upload(
            args.run_dir,
            brand=args.brand,
            private_only=bool(args.private_only),
            only_track=args.only,
            start_date=args.start_date,
            skip_captions=bool(args.skip_captions),
            skip_thumbnail=bool(args.skip_thumbnail),
            force=bool(args.force),
        )
        out: dict = {"enqueue": enq, "host": "b850" if is_b850_host() else "local"}
        if args.drain:
            out["drain"] = drain_upload_queue(
                enq["brand"],
                notify_telegram=not bool(args.no_telegram),
            )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command == "drain":
        res = drain_upload_queue(
            resolve_brand_id(args.brand),
            max_episodes=args.max_episodes,
            notify_telegram=not bool(args.no_telegram),
            dry_run=bool(args.dry_run),
        )
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "status":
        res = get_queue_status(resolve_brand_id(args.brand))
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "retry-failed":
        bid = resolve_brand_id(args.brand)
        res = retry_failed_items(bid, run_id=args.run_id)
        out = {"retry": res, "host": "b850" if is_b850_host() else "local"}
        if args.drain:
            out["drain"] = drain_upload_queue(bid, notify_telegram=not bool(args.no_telegram))
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if args.command == "alert":
        res = send_production_alert(
            args.title,
            args.body,
            level=args.level,
            brand=args.brand,
            photo_path=args.photo,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
