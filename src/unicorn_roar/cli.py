"""Command-Line Interface for 獨角獸那麼叫 (@unicorn-roar) Unattended Video Pipeline (B850M Primary)."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from unicorn_roar.config import (
    B850_REPO_DIR,
    REPO_ROOT,
    get_b850_ssh_cmd,
    is_b850_host,
    load_project_env,
)
from unicorn_roar.pipeline import run_unattended_episode


def _delegate_cli_to_b850(argv: list[str]) -> int:
    """Delegate execution from Alan Hub to B850M primary controller so all heavy/light/upload work runs on B850M."""
    quoted = " ".join(shlex.quote(a) for a in argv)
    remote_cmd = (
        f"export PATH=\"$HOME/.local/bin:$PATH\" && "
        f"[ -f \"$HOME/.config/unicorn-roar/env\" ] && set -a && . \"$HOME/.config/unicorn-roar/env\" && set +a || true; "
        f"cd {shlex.quote(B850_REPO_DIR)} && "
        f".venv/bin/unicorn-roar {quoted}"
    )
    print("[B850M-PRIMARY] 主控已移至 B850M，正在自動轉派整條產線至 B850M 執行（加 --local 才會強制本機執行）...", flush=True)
    cp = subprocess.run([*get_b850_ssh_cmd(), remote_cmd])
    return cp.returncode


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(
        prog="unicorn-roar",
        description="獨角獸那麼叫 (@unicorn-roar) Gemini 4 Carbon 無人值守六幕長篇雙軌產線（B850M 主控優先）",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser("run", help="無人值守一鍵生成 12-15 分鐘 16:9 正片 + 2 分鐘 9:16 推流 Short")
    run_p.add_argument(
        "--pillar",
        choices=[
            "food_labeling",
            "consumer_pricing",
            "wage_labor_stats",
            "industry_policy",
            "macro_housing_policy",
        ],
        default=None,
        help="指定主題類別（預設自動跨五大敏感領域評分挑選最高分議題）",
    )
    run_p.add_argument(
        "--topic",
        type=str,
        default=None,
        help="手動指定題目（預設留空即為 100%% 無人值守自動選題）",
    )
    run_p.add_argument(
        "--scale",
        type=float,
        default=0.85,
        help="篇幅倍率（預設 0.85 ≈ 3,900-4,200 字 / 13-15 分鐘正片；1.0 ≈ 4,700 字 / 18-19 分鐘深度長片）",
    )
    run_p.add_argument(
        "--brand",
        type=str,
        default="unicorn_roar",
        help="選擇品牌設定（預設 unicorn_roar=獨角獸那麼叫；hedgehog_audit / brand2=刺蝟不買單）",
    )
    run_p.add_argument("--run-id", type=str, default=None, help="指定輸出批次 ID")
    run_p.add_argument(
        "--upload",
        action="store_true",
        help="產片完成後直接於主控節點自動推送至 Telegram（使用主控憑證）",
    )
    run_p.add_argument(
        "--youtube",
        action="store_true",
        help="產片完成後直接於主控節點依品牌每日排程上傳至 YouTube（正片 + 封面 + Short + zh-TW 字幕）",
    )
    run_p.add_argument(
        "--youtube-queue",
        action="store_true",
        help="產片完成後加入每日配額保護 YouTube 上傳佇列並立即嘗試上傳（含失敗自動重試與 Telegram 狀態回報）",
    )
    run_p.add_argument(
        "--yt-private-only",
        action="store_true",
        help="搭配 --youtube / --youtube-queue 使用：僅上傳為私人草稿，不自動設定 publishAt 排程時間",
    )
    run_p.add_argument(
        "--sync-hub",
        action="store_true",
        help="產片完成後自動同步至 alan-hub 並由 alan-hub 執行 git push",
    )
    run_p.add_argument(
        "--local",
        action="store_true",
        help="強制在當前機器執行（跳過 Alan Hub -> B850M 自動轉派）",
    )

    args = parser.parse_args()
    force_local = bool(getattr(args, "local", False)) or os.environ.get("UNICORN_FORCE_LOCAL", "").strip() == "1"
    if not is_b850_host() and not force_local:
        fwd_argv = [a for a in sys.argv[1:] if a != "--local"]
        if not fwd_argv:
            fwd_argv = ["run"]
        raise SystemExit(_delegate_cli_to_b850(fwd_argv))

    summary = run_unattended_episode(
        pillar=getattr(args, "pillar", None),
        manual_topic=getattr(args, "topic", None),
        scale_factor=float(getattr(args, "scale", 0.85)),
        run_id=getattr(args, "run_id", None),
        brand=getattr(args, "brand", "unicorn_roar"),
    )

    tg_exc: Exception | None = None
    if getattr(args, "upload", False) or os.environ.get("UNICORN_AUTO_UPLOAD", "").strip() == "1":
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/send_to_telegram.py"),
                    "--run-dir",
                    str(Path(summary["run_dir"])),
                    "--local",
                ],
                check=True,
            )
        except Exception as exc:
            tg_exc = exc
            print(f"[WARN] Telegram delivery encountered an error (continuing to YouTube queue): {exc}", flush=True)

    if getattr(args, "youtube_queue", False) or os.environ.get("UNICORN_AUTO_YOUTUBE_QUEUE", "").strip() == "1":
        q_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/youtube_queue_worker.py"),
            "enqueue",
            "--brand",
            str(summary["brand"]),
            "--run-dir",
            str(Path(summary["run_dir"])),
            "--drain",
            "--local",
        ]
        if getattr(args, "yt_private_only", False):
            q_cmd.append("--private-only")
        subprocess.run(q_cmd, check=True)
    elif getattr(args, "youtube", False) or os.environ.get("UNICORN_AUTO_YOUTUBE", "").strip() == "1":
        yt_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/youtube_upload.py"),
            "upload",
            "--brand",
            str(summary["brand"]),
            "--run-dir",
            str(Path(summary["run_dir"])),
            "--local",
        ]
        if getattr(args, "yt_private_only", False):
            yt_cmd.append("--private-only")
        subprocess.run(yt_cmd, check=True)

    if getattr(args, "sync_hub", False) and is_b850_host():
        sync_script = REPO_ROOT / "scripts/hub_git_push.sh"
        if sync_script.is_file():
            subprocess.run(["bash", str(sync_script), f"chore(run): sync {summary['run_id']}"], check=False)

    print(
        json.dumps(
            {
                "ok": summary["ok"],
                "brand": summary["brand"],
                "channel_name": summary["channel_name"],
                "run_id": summary["run_id"],
                "long_title": summary["long_title"],
                "long_cjk_chars": summary["long_cjk_chars"],
                "short_title": summary["short_title"],
                "short_cjk_chars": summary["short_cjk_chars"],
                "outputs": summary["outputs"],
                "verification": summary["verification"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
