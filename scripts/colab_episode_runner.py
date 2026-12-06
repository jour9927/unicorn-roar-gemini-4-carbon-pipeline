#!/usr/bin/env python3
"""Colab High-Speed Node Episode Runner (B850 Pipeline Parity on NVIDIA RTX PRO 6000).

Executes either:
1. `--stage discover_crawl`: Autonomous Topic Radar (with optional `--exclude-pillars` so multi-episode
   batches span distinct pillars without thematic overlap) + 15-source Public Web & Regulatory Crawler.
2. `--stage render_episode`: Loads exact crawled `00_winner.json` + `02_research_dossier.json` (and
   pre-generated `temp/llm_passes_out.json` or falls back to local 32B GPU LLM), runs:
   - Phase 3b: Blueprint sanitization, legal shield, Brand-2 rebranding (`03_episode_blueprint.json`)
   - Phase 4 : Studio 50:50 Taiwanese CosyVoice3 narration synthesis (`-13.0 LUFS`) on RTX PRO 6000
   - Phase 5 : Wikimedia + 24-step SDXL Base 1.0 photorealistic scene visuals on RTX PRO 6000
   - Phase 6 : Headless Chromium DOM evidence cards + 75 HD B-roll clips + Brand corner watermark +
               48-core Blackwell `h264_nvenc` composition (`1920x1080` Long + `1080x1920` Short)
   - Verification: `ffprobe` validation + `06_run_summary.json` (100% B850 schema parity).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rich.console import Console

from unicorn_roar.composer.video_composer import compose_long_and_short_videos
from unicorn_roar.config import (
    get_brand_runs_dir,
    load_channel_profile,
    set_active_brand,
)
from unicorn_roar.discovery.topic_radar import (
    ALL_PILLARS,
    TopicCandidate,
    discover_and_select_topic,
)
from unicorn_roar.discovery.web_crawler import ResearchDossier, build_research_dossier
from unicorn_roar.pipeline import _probe_video
from unicorn_roar.scriptwriter.generator import generate_episode_blueprint
from unicorn_roar.visuals.image_gen import generate_episode_ai_images
from unicorn_roar.voice.cloner import synthesize_episode_narration

console = Console()


def stage_discover_crawl(
    brand: str,
    run_id: str,
    pillar: str | None = None,
    exclude_pillars: list[str] | None = None,
) -> dict:
    bid = set_active_brand(brand)
    run_dir = get_brand_runs_dir(bid) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    winner_file = run_dir / "00_winner.json"
    dossier_file = run_dir / "02_research_dossier.json"
    if winner_file.exists() and dossier_file.exists():
        winner = TopicCandidate.model_validate_json(winner_file.read_text(encoding="utf-8"))
        dossier = ResearchDossier.model_validate_json(dossier_file.read_text(encoding="utf-8"))
        console.print(f"[green]✓ Reusing cached topic & dossier for {run_id}: {winner.proposed_title}[/]")
        return {"run_id": run_id, "pillar": winner.pillar, "topic": winner.proposed_title, "citations": len(dossier.citations)}

    excluded = set(exclude_pillars or [])
    console.print(f"[cyan][1/6] 自動巡檢公開議題與篩選最佳主題 (excluded_pillars={sorted(excluded)})...[/]")
    if pillar:
        winner, all_candidates = discover_and_select_topic(pillar_filter=pillar)
    else:
        _, raw_all = discover_and_select_topic(pillar_filter=None)
        filtered = [c for c in raw_all if c.pillar not in excluded]
        if not filtered:
            filtered = raw_all
        for idx, c in enumerate(filtered, 1):
            c.rank = idx
        winner = filtered[0]
        all_candidates = filtered

    winner_file.write_text(winner.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "01_topic_candidates.json").write_text(
        json.dumps([c.model_dump() for c in all_candidates], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(f"  ✓ 鎖定主題：[{winner.pillar}] [bold white]{winner.proposed_title}[/] (score={winner.score})")

    console.print("[cyan][2/6] 啟動多源公開資訊與跨國法規爬蟲...[/]")
    dossier = build_research_dossier(
        topic=winner.proposed_title,
        category=winner.pillar,
        extra_queries=winner.search_queries,
        max_citations=15,
    )
    dossier_file.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"  ✓ 爬取並綁定 [bold green]{len(dossier.citations)}[/] 筆公開來源與跨國法規引用")
    return {
        "run_id": run_id,
        "pillar": winner.pillar,
        "topic": winner.proposed_title,
        "citations": len(dossier.citations),
    }


def stage_render_episode(
    brand: str,
    run_id: str,
    scale_factor: float = 0.86,
) -> dict:
    # Force direct execution on this high-speed CUDA node (no SSH hop, no tunnel loop)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["UNICORN_IS_B850"] = "1"
    os.environ["UNICORN_COMPUTE_PRIORITY"] = "local_only"
    os.environ.setdefault("UNICORN_COMPOSE_WORKERS", "10")

    bid = set_active_brand(brand)
    profile = load_channel_profile(bid)
    ch_name = profile["channel"]["name"]
    ch_handle = profile["channel"]["handle"]
    run_dir = get_brand_runs_dir(bid) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    winner = TopicCandidate.model_validate_json((run_dir / "00_winner.json").read_text(encoding="utf-8"))
    dossier = ResearchDossier.model_validate_json((run_dir / "02_research_dossier.json").read_text(encoding="utf-8"))

    console.rule(f"[bold yellow]{ch_name} ({ch_handle}) 高速節點六幕雙軌產線｜Run {run_id}")

    bp_path = run_dir / "03_episode_blueprint.json"
    if bp_path.exists():
        from unicorn_roar.scriptwriter.generator import EpisodeBlueprint

        blueprint = EpisodeBlueprint.model_validate_json(bp_path.read_text(encoding="utf-8"))
        console.print(f"[green]✓ Reusing cached 03_episode_blueprint.json ({blueprint.long_cjk_chars} CJK chars)[/]")
    else:
        console.print("[cyan][3/6] 組裝六幕式蒸餾文案藍圖與法務邊界聲明...[/]")
        blueprint = generate_episode_blueprint(
            candidate=winner,
            dossier=dossier,
            run_dir=run_dir,
            scale_factor=scale_factor,
        )
        bp_path.write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        f"  ✓ 正片標題：[bold yellow]{blueprint.long_video.title}[/] "
        f"({len(blueprint.long_video.scenes)} 場景 / {blueprint.long_cjk_chars} 中文字)"
    )
    console.print(
        f"  ✓ Short 標題：[bold yellow]{blueprint.short_video.title}[/] "
        f"({len(blueprint.short_video.scenes)} 場景 / {blueprint.short_cjk_chars} 中文字)"
    )

    console.print("[cyan][4/6] 執行 RTX PRO 6000 台灣腔 50:50 CosyVoice3 配音與逐句時間軸對齊...[/]")
    tts_map = synthesize_episode_narration(blueprint, run_dir, brand=bid)
    console.print(f"  ✓ 完成 [bold green]{len(tts_map)}[/] 段配音（自動剪氣口 + -13.0 LUFS 廣播級響度標準化）")

    console.print("[cyan][5/6] 執行 RTX PRO 6000 24-Step SDXL 情境產圖與公文證據卡準備...[/]")
    ai_images = generate_episode_ai_images(blueprint, run_dir)
    console.print(f"  ✓ 完成 [bold green]{len(ai_images)}[/] 張高解析視覺場景圖")

    console.print("[cyan][6/6] 執行 48 核心 + Blackwell NVENC 合成 1920x1080 正片與 1080x1920 Short...[/]")
    composed = compose_long_and_short_videos(
        blueprint=blueprint,
        dossier=dossier,
        tts_map=tts_map,
        ai_images=ai_images,
        run_dir=run_dir,
    )

    long_probe = _probe_video(Path(composed["long_video_path"]))
    short_probe = _probe_video(Path(composed["short_video_path"]))

    summary = {
        "ok": True,
        "brand": bid,
        "channel_name": ch_name,
        "channel_handle": ch_handle,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "selected_topic": winner.model_dump(),
        "citations_count": len(dossier.citations),
        "long_cjk_chars": blueprint.long_cjk_chars,
        "short_cjk_chars": blueprint.short_cjk_chars,
        "long_scene_count": len(blueprint.long_video.scenes),
        "short_scene_count": len(blueprint.short_video.scenes),
        "long_title": blueprint.long_video.title,
        "short_title": blueprint.short_video.title,
        "outputs": composed,
        "verification": {
            "long_probe": long_probe,
            "short_probe": short_probe,
        },
    }
    (run_dir / "06_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console.print(
        f"[bold green]✓ 成片完成！正片：{long_probe['duration_sec']}s ({long_probe['duration_min']}m, {long_probe['size_mb']}MB)｜"
        f"Short：{short_probe['duration_sec']}s ({short_probe['size_mb']}MB)[/]"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["discover_crawl", "render_episode"], required=True)
    ap.add_argument("--brand", type=str, default="hedgehog_audit")
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--pillar", type=str, default=None)
    ap.add_argument("--exclude-pillars", type=str, default="")
    ap.add_argument("--scale", type=float, default=0.86)
    args = ap.parse_args()

    excl = [x.strip() for x in args.exclude_pillars.split(",") if x.strip()]
    if args.stage == "discover_crawl":
        res = stage_discover_crawl(
            brand=args.brand,
            run_id=args.run_id,
            pillar=args.pillar,
            exclude_pillars=excl,
        )
    else:
        res = stage_render_episode(
            brand=args.brand,
            run_id=args.run_id,
            scale_factor=args.scale,
        )
    print("COLAB_STAGE_DONE=" + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
