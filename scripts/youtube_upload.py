#!/usr/bin/env python3
"""Multi-Brand YouTube Data API v3 Scheduled Uploader CLI (B850M Primary).

Examples:
  # 1. Install Google Cloud OAuth client_secret.json to B850 (per-brand isolated):
  .venv/bin/python scripts/youtube_upload.py setup-secret --brand hedgehog_audit --file ~/Downloads/client_secret.json

  # 2. Authorize channel on B850 (auto SSH -L tunnel from Mac so browser redirects straight to B850):
  .venv/bin/python scripts/youtube_upload.py auth --brand hedgehog_audit

  # 3. Verify bound channel identity & next scheduled slot:
  .venv/bin/python scripts/youtube_upload.py verify --brand hedgehog_audit

  # 4. Dry-run schedule preview for one or more episodes:
  .venv/bin/python scripts/youtube_upload.py upload --brand hedgehog_audit --run-dir runs/hedgehog_audit/hh_ep01 --dry-run

  # 5. Execute scheduled upload (Long 19:00 + Short 21:00 Asia/Taipei + zh-TW SRT captions):
  .venv/bin/python scripts/youtube_upload.py upload --brand hedgehog_audit --run-dir runs/hedgehog_audit/hh_ep01 --sync-run
"""
from __future__ import annotations

import argparse
import datetime as dt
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
    B850_SSH_ALIAS,
    CONFIG_DIR,
    get_b850_ssh_cmd,
    is_b850_host,
    load_project_env,
    resolve_brand_id,
)
from unicorn_roar.delivery.youtube_uploader import (
    authorize_brand_youtube,
    count_unpublished_buffer_episodes,
    get_brand_youtube_status,
    install_client_secret,
    plan_or_upload_episodes,
    reschedule_unpublished_episodes,
    validate_client_secret_file,
    verify_brand_youtube,
)


def _to_repo_rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except Exception:
        return str(p)


def _rsync_run_outputs_to_b850(run_dir: Path) -> None:
    rel = _to_repo_rel(run_dir)
    if Path(rel).is_absolute():
        raise ValueError(f"--sync-run requires a run_dir inside repo root ({REPO_ROOT}): {run_dir}")
    ssh_cfg = CONFIG_DIR / "ssh_tailscale_mesh.conf"
    rsync_ssh = f"ssh -F {shlex.quote(str(ssh_cfg))} -o BatchMode=yes" if ssh_cfg.exists() else "ssh -o BatchMode=yes"
    remote_dir = f"{B850_REPO_DIR}/{rel}"
    subprocess.run([*get_b850_ssh_cmd(), f"mkdir -p {shlex.quote(remote_dir + '/output')}"], check=True)
    for fname in ("00_winner.json", "01_topic_candidates.json", "02_research_dossier.json", "03_episode_blueprint.json", "06_run_summary.json"):
        src_f = run_dir / fname
        if src_f.is_file():
            subprocess.run(
                ["rsync", "-az", "-e", rsync_ssh, str(src_f), f"{B850_SSH_ALIAS}:{remote_dir}/{fname}"],
                check=True,
            )
    out_dir = run_dir / "output"
    if out_dir.is_dir():
        print(f"[Sync -> B850] Syncing {rel}/output/ to B850M...", flush=True)
        subprocess.run(
            ["rsync", "-az", "--progress", "-e", rsync_ssh, f"{out_dir}/", f"{B850_SSH_ALIAS}:{remote_dir}/output/"],
            check=True,
        )


def _dispatch_b850(
    forwarded_args: list[str],
    *,
    local_port_forward: int | None = None,
    interactive_tty: bool = False,
) -> int:
    ssh_cmd = list(get_b850_ssh_cmd())
    if local_port_forward is not None:
        ssh_cmd.extend(["-o", "ExitOnForwardFailure=yes", "-L", f"{local_port_forward}:127.0.0.1:{local_port_forward}"])
    if interactive_tty and sys.stdin.isatty():
        ssh_cmd.append("-t")
    quoted = " ".join(shlex.quote(x) for x in forwarded_args)
    remote_cmd = (
        f'export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 && '
        f'cd {shlex.quote(B850_REPO_DIR)} && '
        f".venv/bin/python -u scripts/youtube_upload.py {quoted}"
    )
    cp = subprocess.run([*ssh_cmd, remote_cmd])
    return cp.returncode


def _parse_date(raw: str | None) -> dt.date | None:
    if not raw:
        return None
    return dt.date.fromisoformat(raw.strip())


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    load_project_env()
    parser = argparse.ArgumentParser(
        description="獨角獸那麼叫 / 刺蝟不買單 YouTube Data API v3 排程上傳器（B850M 主控優先）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # setup-secret
    p_sec = sub.add_parser("setup-secret", help="匯入 Google Cloud OAuth client_secret.json 到 B850 品牌專屬目錄")
    p_sec.add_argument("--brand", required=True, help="品牌 ID（如 hedgehog_audit / unicorn_roar）")
    p_sec.add_argument("--file", type=Path, required=True, help="本機下載的 client_secret*.json 路徑")
    p_sec.add_argument("--local", action="store_true", help="安裝到目前主機而非派送至 B850")

    # auth
    p_auth = sub.add_parser("auth", help="執行 YouTube OAuth2 授權並綁定驗證頻道身分")
    p_auth.add_argument("--brand", required=True, help="品牌 ID（如 hedgehog_audit / unicorn_roar）")
    p_auth.add_argument("--port", type=int, default=8765, help="OAuth localhost callback 連接埠（預設 8765）")
    p_auth.add_argument("--manual", action="store_true", help="手動複製貼上回調網址模式（不開本機 callback server）")
    p_auth.add_argument("--code", type=str, default=None, help="搭配 --manual 直接傳入授權碼或回調 URL")
    p_auth.add_argument("--open-browser", action="store_true", help="自動嘗試開啟本機瀏覽器")
    p_auth.add_argument("--allow-handle-mismatch", action="store_true", help="若頻道實際 handle 與 YAML 預設不同時允許綁定")
    p_auth.add_argument("--local", action="store_true", help="在目前主機執行（略過 B850 轉派）")

    # verify
    p_ver = sub.add_parser("verify", help="唯讀檢查品牌 OAuth 憑證、綁定頻道與下一個排程時段")
    p_ver.add_argument("--brand", required=True, help="品牌 ID（如 hedgehog_audit / unicorn_roar）")
    p_ver.add_argument("--local", action="store_true", help="在目前主機執行")

    # status
    p_st = sub.add_parser("status", help="檢視品牌排程上傳帳本 (schedule_ledger.json)、每日配額與下次可用時段")
    p_st.add_argument("--brand", required=True, help="品牌 ID（如 hedgehog_audit / unicorn_roar）")
    p_st.add_argument("--local", action="store_true", help="在目前主機執行")

    # buffer-check
    p_buf = sub.add_parser("buffer-check", help="檢查未來未公開排程與佇列庫存集數，避免過量產出過期時事")
    p_buf.add_argument("--brand", required=True, help="品牌 ID")
    p_buf.add_argument("--max-buffer", type=int, default=None, help="覆寫最大預儲集數上限（0=不限制）")
    p_buf.add_argument("--local", action="store_true", help="在目前主機執行")

    # reschedule
    p_rs = sub.add_parser("reschedule", help="重排已上傳尚未公開之預約影片發布日期（如對齊原頻道週更每週五 19:00）")
    p_rs.add_argument("--brand", required=True, help="品牌 ID")
    p_rs.add_argument("--start-date", type=str, required=True, help="首集新發布日 (YYYY-MM-DD，Asia/Taipei)")
    p_rs.add_argument("--interval-days", type=int, default=None, help="每集間隔天數（預設依 YAML，週更為 7）")
    p_rs.add_argument("--dry-run", action="store_true", help="僅預演重排日期，不呼叫 YouTube API")
    p_rs.add_argument("--local", action="store_true", help="在目前主機執行")

    # thumbnail
    p_th = sub.add_parser("thumbnail", help="生成或重新生成指定集數的 16:9 高點擊 YouTube 封面縮圖 (1280x720)")
    p_th.add_argument("--brand", default=None, help="品牌 ID（留空自動偵測）")
    p_th.add_argument("--run-dir", type=Path, required=True, help="集數目錄")
    p_th.add_argument("--force", action="store_true", help="強制重新合成覆蓋既有封面")
    p_th.add_argument("--force-hero", action="store_true", help="強制重新渲染 RealVisXL V5.0 封面底圖")
    p_th.add_argument("--set-youtube", action="store_true", help="生成後若該集已上傳 YouTube，立即呼叫 thumbnails.set 更新線上封面")
    p_th.add_argument("--local", action="store_true", help="在目前主機執行")

    # upload
    p_up = sub.add_parser("upload", help="依品牌每日排程上傳正片 + 導流 Short（含封面縮圖、說明欄、Tags 與繁中 SRT 字幕）")
    p_up.add_argument("--brand", default=None, help="品牌 ID（若留空自動從 06_run_summary.json 偵測）")
    p_up.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        required=True,
        help="要上傳的集數目錄（可重複指定多個 --run-dir 依序自動排日）",
    )
    p_up.add_argument("--dry-run", action="store_true", help="只檢查檔案並預演排程時間表，不呼叫 YouTube API")
    p_up.add_argument("--private-only", action="store_true", help="僅上傳為私人草稿，不設定 publishAt 預約公開")
    p_up.add_argument("--start-date", type=str, default=None, help="指定起始排程日期 (YYYY-MM-DD，Asia/Taipei)")
    p_up.add_argument("--interval-days", type=int, default=None, help="覆寫每集間隔天數（預設依 YAML，通常為 1 天）")
    p_up.add_argument("--only", choices=["both", "long", "short"], default="both", help="只上傳正片、只上傳 Short 或雙軌皆上傳")
    p_up.add_argument("--skip-captions", action="store_true", help="略過繁體中文 .srt 字幕軌上傳")
    p_up.add_argument("--skip-thumbnail", action="store_true", help="略過 16:9 封面縮圖生成與 thumbnails.set 上傳")
    p_up.add_argument("--no-quota-guard", action="store_true", help="關閉每日 PT 配額保護上限檢查")
    p_up.add_argument("--no-sync-channel", action="store_true", help="不先查詢頻道上既有預約時間，只看本機帳本")
    p_up.add_argument("--sync-run", action="store_true", help="從 Alan Hub 執行時，先將本機集數 output/ 同步至 B850 再上傳")
    p_up.add_argument("--force", action="store_true", help="強制重新上傳（忽略帳本中已上傳紀錄）")
    p_up.add_argument("--local", action="store_true", help="在目前主機執行（略過 B850 轉派）")

    args = parser.parse_args()
    force_local = bool(getattr(args, "local", False)) or os.environ.get("UNICORN_FORCE_LOCAL", "").strip() == "1"

    # ---- setup-secret ----
    if args.command == "setup-secret":
        bid = resolve_brand_id(args.brand)
        src = args.file.expanduser().resolve()
        info = validate_client_secret_file(src)
        if not is_b850_host() and not force_local:
            raw_json = src.read_text(encoding="utf-8")
            remote_py = (
                "import os, pathlib, sys; "
                "d = pathlib.Path.home() / '.config' / 'unicorn-roar' / 'youtube' / sys.argv[1]; "
                "d.mkdir(parents=True, exist_ok=True); os.chmod(d, 0o700); "
                "p = d / 'client_secret.json'; p.write_text(sys.stdin.read(), encoding='utf-8'); os.chmod(p, 0o600); "
                "print(str(p))"
            )
            cp = subprocess.run(
                [*get_b850_ssh_cmd(), f"python3 -c {shlex.quote(remote_py)} {shlex.quote(bid)}"],
                input=raw_json,
                text=True,
                capture_output=True,
            )
            if cp.returncode != 0:
                raise SystemExit(f"Failed to install client_secret.json on B850: {cp.stderr or cp.stdout}")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "host": "b850",
                        "brand": bid,
                        "dest": cp.stdout.strip(),
                        **info,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        res = install_client_secret(bid, src)
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # ---- auth ----
    if args.command == "auth":
        bid = resolve_brand_id(args.brand)
        if not is_b850_host() and not force_local:
            fwd = ["auth", "--brand", bid, "--port", str(args.port), "--local"]
            if args.manual:
                fwd.append("--manual")
            if args.code:
                fwd += ["--code", args.code]
            if args.allow_handle_mismatch:
                fwd.append("--allow-handle-mismatch")
            if not args.manual:
                print(
                    f"[B850M-PRIMARY] 開啟 SSH 本機埠轉發 (127.0.0.1:{args.port} -> B850:{args.port}) 進行 YouTube OAuth 授權...",
                    flush=True,
                )
            rc = _dispatch_b850(
                fwd,
                local_port_forward=None if args.manual else args.port,
                interactive_tty=bool(args.manual and not args.code),
            )
            raise SystemExit(rc)

        res = authorize_brand_youtube(
            bid,
            port=args.port,
            open_browser=bool(args.open_browser),
            manual=bool(args.manual),
            redirect_url_or_code=args.code,
            allow_handle_mismatch=bool(args.allow_handle_mismatch),
        )
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # ---- verify ----
    if args.command == "verify":
        bid = resolve_brand_id(args.brand)
        if not is_b850_host() and not force_local:
            raise SystemExit(_dispatch_b850(["verify", "--brand", bid, "--local"]))
        res = verify_brand_youtube(bid)
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # ---- status ----
    if args.command == "status":
        bid = resolve_brand_id(args.brand)
        if not is_b850_host() and not force_local:
            raise SystemExit(_dispatch_b850(["status", "--brand", bid, "--local"]))
        out = get_brand_youtube_status(bid)
        out["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    # ---- buffer-check ----
    if args.command == "buffer-check":
        bid = resolve_brand_id(args.brand)
        if not is_b850_host() and not force_local:
            fwd = ["buffer-check", "--brand", bid, "--local"]
            if args.max_buffer is not None:
                fwd += ["--max-buffer", str(args.max_buffer)]
            raise SystemExit(_dispatch_b850(fwd))
        out = count_unpublished_buffer_episodes(bid, max_buffer_override=args.max_buffer)
        out["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    # ---- reschedule ----
    if args.command == "reschedule":
        bid = resolve_brand_id(args.brand)
        if not is_b850_host() and not force_local:
            fwd = ["reschedule", "--brand", bid, "--start-date", args.start_date, "--local"]
            if args.interval_days is not None:
                fwd += ["--interval-days", str(args.interval_days)]
            if args.dry_run:
                fwd.append("--dry-run")
            raise SystemExit(_dispatch_b850(fwd))
        out = reschedule_unpublished_episodes(
            bid,
            start_date=dt.date.fromisoformat(args.start_date.strip()),
            interval_days=args.interval_days,
            dry_run=bool(args.dry_run),
        )
        out["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    # ---- thumbnail ----
    if args.command == "thumbnail":
        if not is_b850_host() and not force_local:
            fwd = ["thumbnail", "--run-dir", _to_repo_rel(args.run_dir), "--local"]
            if args.brand:
                fwd += ["--brand", resolve_brand_id(args.brand)]
            if args.force:
                fwd.append("--force")
            if args.force_hero:
                fwd.append("--force-hero")
            if args.set_youtube:
                fwd.append("--set-youtube")
            raise SystemExit(_dispatch_b850(fwd))
        from unicorn_roar.delivery.youtube_uploader import (
            QUOTA_THUMBNAIL_SET,
            _ensure_quota_available,
            _load_youtube_service_and_verify,
            _upload_video_thumbnail,
            get_brand_youtube_settings,
            load_schedule_ledger,
            record_quota_usage,
            save_schedule_ledger,
        )
        from unicorn_roar.visuals.thumbnail_gen import generate_episode_thumbnail

        out_p = generate_episode_thumbnail(
            args.run_dir,
            brand=args.brand,
            force=bool(args.force or args.force_hero),
            force_hero=bool(args.force_hero),
        )
        yt_set_info: dict | None = None
        if args.set_youtube:
            run_path = args.run_dir.resolve()
            sum_f = run_path / "06_run_summary.json"
            sum_d = json.loads(sum_f.read_text(encoding="utf-8")) if sum_f.is_file() else {}
            bid = resolve_brand_id(args.brand or sum_d.get("brand"))
            settings = get_brand_youtube_settings(bid)
            ledger = load_schedule_ledger(settings)
            ep_rec = (ledger.get("episodes") or {}).get(run_path.name) or {}
            yt_rec_file = run_path / "07_youtube_upload.json"
            yt_rec = json.loads(yt_rec_file.read_text(encoding="utf-8")) if yt_rec_file.is_file() else {}
            vid = ((ep_rec.get("long") or {}).get("video_id") or (yt_rec.get("long") or {}).get("video_id") or "").strip()
            if not vid:
                yt_set_info = {"ok": False, "skipped": True, "reason": "no_uploaded_long_video_id"}
            else:
                _ensure_quota_available(settings, QUOTA_THUMBNAIL_SET, f"thumbnails.set:{run_path.name}")
                youtube, _ = _load_youtube_service_and_verify(settings)
                th_resp = _upload_video_thumbnail(youtube, video_id=vid, thumbnail_path=out_p)
                q_state = record_quota_usage(settings, QUOTA_THUMBNAIL_SET, f"thumbnails.set:{run_path.name}")
                thumb_url = str(th_resp.get("thumbnail_url") or "")
                if not thumb_url:
                    items = th_resp.get("items") or [{}]
                    thumb_url = str(
                        ((items[0].get("maxres") or items[0].get("high") or items[0].get("default") or {}).get("url"))
                        or ""
                    )
                if isinstance(ep_rec.get("long"), dict):
                    ep_rec["long"]["thumbnail_status"] = "uploaded"
                    ep_rec["long"]["thumbnail_file"] = out_p.name
                    if thumb_url:
                        ep_rec["long"]["thumbnail_url"] = thumb_url
                    save_schedule_ledger(settings, ledger)
                if yt_rec_file.is_file() and isinstance(yt_rec.get("long"), dict):
                    yt_rec["long"]["thumbnail_status"] = "uploaded"
                    yt_rec["long"]["thumbnail_file"] = out_p.name
                    if thumb_url:
                        yt_rec["long"]["thumbnail_url"] = thumb_url
                    yt_rec_file.write_text(json.dumps(yt_rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                yt_set_info = {
                    "ok": True,
                    "video_id": vid,
                    "thumbnail_url": thumb_url or None,
                    "quota_used": q_state["used_units"],
                    "quota_remaining": q_state["remaining_units"],
                }

        meta_p = out_p.parent / "thumbnail_meta.json"
        meta_d = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        print(
            json.dumps(
                {
                    "ok": True,
                    "thumbnail_path": str(out_p),
                    "size_kb": round(out_p.stat().st_size / 1024, 1),
                    "archetype": meta_d.get("archetype"),
                    "color_polarity": meta_d.get("color_polarity"),
                    "font_size": meta_d.get("font_size"),
                    "youtube_set": yt_set_info,
                    "host": "b850" if is_b850_host() else "local",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    # ---- upload ----
    if args.command == "upload":
        if not is_b850_host() and not force_local:
            if args.sync_run:
                for rd in args.run_dir:
                    _rsync_run_outputs_to_b850(rd)
            fwd = ["upload", "--local"]
            if args.brand:
                fwd += ["--brand", resolve_brand_id(args.brand)]
            for rd in args.run_dir:
                fwd += ["--run-dir", _to_repo_rel(rd)]
            if args.dry_run:
                fwd.append("--dry-run")
            if args.private_only:
                fwd.append("--private-only")
            if args.start_date:
                fwd += ["--start-date", args.start_date]
            if args.interval_days is not None:
                fwd += ["--interval-days", str(args.interval_days)]
            if args.only != "both":
                fwd += ["--only", args.only]
            if args.skip_captions:
                fwd.append("--skip-captions")
            if args.skip_thumbnail:
                fwd.append("--skip-thumbnail")
            if args.no_quota_guard:
                fwd.append("--no-quota-guard")
            if args.no_sync_channel:
                fwd.append("--no-sync-channel")
            if args.force:
                fwd.append("--force")
            raise SystemExit(_dispatch_b850(fwd))

        res = plan_or_upload_episodes(
            run_dirs=args.run_dir,
            brand=args.brand,
            dry_run=bool(args.dry_run),
            private_only=bool(args.private_only),
            only_track=args.only,
            start_date=_parse_date(args.start_date),
            interval_days=args.interval_days,
            skip_captions=bool(args.skip_captions),
            skip_thumbnail=bool(args.skip_thumbnail),
            sync_channel_schedule=not bool(args.no_sync_channel),
            enforce_quota_guard=not bool(args.no_quota_guard),
            force=bool(args.force),
        )
        res["host"] = "b850" if is_b850_host() else "local"
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
