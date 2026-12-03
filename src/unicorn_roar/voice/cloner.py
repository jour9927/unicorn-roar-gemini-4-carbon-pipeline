"""V2 PyTorch Owner Voice Cloning Orchestrator (CosyVoice3 Studio + F5-TTS Engine-Decoupled)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from unicorn_roar.config import (
    DEFAULT_BRAND,
    REPO_ROOT,
    get_active_brand,
    get_compute_priority,
    get_cosy3_python_bin,
    get_runtime_endpoint_path,
    get_voice_pack_dir,
    is_b850_host,
    resolve_brand_id,
)
from unicorn_roar.remote.rtx6000_client import (
    RTX6000WorkerClient,
    RemoteWorkerEndpoint,
)
from unicorn_roar.scriptwriter.generator import EpisodeBlueprint

_BGM_SKIP_FILES = {"clean_pluck_loop_bgm.wav", "investigative_pizzicato_bgm.mp3", "hybrid_5050_dit_delta.pt"}


def _upload_pack_file_safe(client: RTX6000WorkerClient, local_file: Path, remote_rel_path: str, chunk_bytes: int = 1_800_000) -> None:
    data = local_file.read_bytes()
    if len(data) <= chunk_bytes:
        client.upload_bytes(data, remote_rel_path)
        return
    part_dir = f"{remote_rel_path}.parts"
    client.exec_sync(f"rm -rf {part_dir} && mkdir -p {part_dir}")
    n_parts = (len(data) + chunk_bytes - 1) // chunk_bytes
    for idx in range(n_parts):
        client.upload_bytes(data[idx * chunk_bytes : (idx + 1) * chunk_bytes], f"{part_dir}/p_{idx:04d}")
    client.exec_sync(f"mkdir -p $(dirname {remote_rel_path}) && cat {part_dir}/p_* > {remote_rel_path} && rm -rf {part_dir}", timeout=60.0)


def _ensure_remote_voice_pack(
    client: RTX6000WorkerClient,
    local_pack: Path,
    brand_id: str = DEFAULT_BRAND,
) -> str:
    """Sync voice pack files to remote GPU worker with exact byte-size verification (never keeps stale weights!)."""
    remote_pack = "voice_pack_out" if brand_id == DEFAULT_BRAND else f"voice_pack_{brand_id}"
    stat_res = client.exec_sync(
        f"mkdir -p {remote_pack} && rm -f {remote_pack}/hybrid_5050_dit_delta.pt && "
        f"stat -c '%n|%s' {remote_pack}/* 2>/dev/null || true"
    )
    remote_sizes: dict[str, int] = {}
    for ln in (stat_res.get("stdout") or "").splitlines():
        if "|" in ln:
            r_path, sz_s = ln.strip().rsplit("|", 1)
            if sz_s.isdigit():
                remote_sizes[Path(r_path).name] = int(sz_s)

    for f in sorted(local_pack.glob("*")):
        if not f.is_file() or f.name in _BGM_SKIP_FILES or f.name.startswith("."):
            continue
        local_sz = f.stat().st_size
        if remote_sizes.get(f.name) != local_sz:
            _upload_pack_file_safe(client, f, f"{remote_pack}/{f.name}")
    return remote_pack


def _has_local_cosy3_runtime() -> bool:
    cosy_repo = Path(os.environ.get("COSYVOICE_REPO", str(REPO_ROOT / "cosyvoice_repo")))
    cosy_model = Path(os.environ.get("COSYVOICE_MODEL_DIR", str(REPO_ROOT / "Fun-CosyVoice3-0.5B-2512")))
    return (cosy_repo / "cosyvoice/cli/cosyvoice.py").exists() and (cosy_model / "hift.pt").exists()


def _probe_local_cuda_free_gib() -> float:
    """Non-intrusive VRAM check via nvidia-smi (zero CUDA context allocation)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        return float(first) / 1024.0
    except Exception:
        return 0.0


def _run_local_tts_engine(
    local_pack: Path,
    allow_f5_fallback: bool,
    segments_req: list[dict[str, Any]],
    local_req_file: Path,
    audio_out_dir: Path,
    requires_cosy3: bool,
) -> dict[str, dict[str, Any]]:
    py_bin = str(get_cosy3_python_bin() or sys.executable) if requires_cosy3 else sys.executable
    req_data = {
        "voice_pack_dir": str(local_pack),
        "allow_f5_fallback": allow_f5_fallback,
        "segments": segments_req,
    }
    local_req_file.write_text(json.dumps(req_data, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run(
        [
            py_bin,
            str(REPO_ROOT / "scripts/rtx6000_gpu_engine.py"),
            "--task",
            "synthesize_voice",
            "--req",
            str(local_req_file),
            "--out",
            str(audio_out_dir),
        ],
        check=True,
    )
    res_data = json.loads((audio_out_dir / "tts_results.json").read_text(encoding="utf-8"))
    return {seg["id"]: {**seg, "local_path": str(audio_out_dir / seg["file"])} for seg in res_data["segments"]}


def synthesize_episode_narration(
    blueprint: EpisodeBlueprint,
    run_dir: Path,
    brand: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Synthesize all Long & Short segments with engine-matched rules & `-13.0 LUFS` broadcast loudness."""
    bid = resolve_brand_id(brand) if brand is not None else get_active_brand()
    local_pack = get_voice_pack_dir(bid)
    if not (local_pack / "voice_manifest.json").exists():
        raise FileNotFoundError(f"Owner voice reference pack missing at {local_pack}/voice_manifest.json")

    requires_cosy3 = (local_pack / "hedgehog_cosy3_spk2info.pt").exists()
    allow_f5_fallback = os.environ.get("UNICORN_ALLOW_F5_FALLBACK", "0").strip() == "1"
    expected_engine = "cosyvoice3_5050" if requires_cosy3 else "f5_tts"

    cached_res = run_dir / "audio" / "tts_results.json"
    if cached_res.exists():
        try:
            res_data = json.loads(cached_res.read_text(encoding="utf-8"))
            cached_eng = res_data.get("engine")
            engine_ok = (not requires_cosy3) or (cached_eng == expected_engine) or allow_f5_fallback
            if engine_ok:
                by_id = {}
                for seg in res_data["segments"]:
                    lp = run_dir / "audio" / seg["file"]
                    if lp.exists():
                        seg["local_path"] = str(lp)
                        by_id[seg["id"]] = seg
                expected_ids = {s.scene_id for s in blueprint.long_video.scenes} | {
                    s.scene_id for s in blueprint.short_video.scenes
                }
                if expected_ids.issubset(by_id.keys()):
                    return by_id
        except Exception:
            pass

    segments_req = []
    for sc in blueprint.long_video.scenes:
        segments_req.append(
            {
                "id": sc.scene_id,
                "text": sc.narration,
                "voice_style": sc.voice_style,
                "speed": 0.96,       # F5-TTS duration scale
                "cosy_speed": 1.00,  # CosyVoice3 native 1.0x (zero mel interpolation)
                "max_chars_per_line": 18,
                "is_short": False,
            }
        )
    for sc in blueprint.short_video.scenes:
        segments_req.append(
            {
                "id": sc.scene_id,
                "text": sc.narration,
                "voice_style": sc.voice_style if sc.voice_style != "narrative_explain" else "short_energetic",
                "speed": 1.03,
                "cosy_speed": 1.03,
                "max_chars_per_line": 13,
                "is_short": True,
            }
        )

    audio_out_dir = run_dir / "audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    local_req_file = run_dir / "temp" / "tts_req.json"
    local_req_file.parent.mkdir(parents=True, exist_ok=True)

    priority = get_compute_priority()
    on_b850 = is_b850_host()
    local_cosy_ready = (not requires_cosy3) or _has_local_cosy3_runtime()
    min_cuda_gib = 3.2 if requires_cosy3 else 2.2

    # B850M-First Primary Execution: run directly on B850M RTX 5070 Ti (or local CPU if VRAM busy & Colab offline)
    if priority in ("b850_first", "local_only") and on_b850 and local_cosy_ready:
        free_gib = _probe_local_cuda_free_gib()
        if priority == "local_only" or free_gib >= min_cuda_gib:
            try:
                print(
                    f"[B850M-PRIMARY] Running local PyTorch TTS ({expected_engine}) on B850M "
                    f"(free CUDA VRAM={free_gib:.2f} GiB)...",
                    flush=True,
                )
                return _run_local_tts_engine(
                    local_pack, allow_f5_fallback, segments_req, local_req_file, audio_out_dir, requires_cosy3
                )
            except Exception as local_exc:
                if priority == "local_only":
                    raise
                print(f"[WARN] B850M local TTS encountered error ({local_exc}); checking secondary fallback.", file=sys.stderr)
        else:
            print(
                f"[B850M-VRAM-GUARD] Free CUDA VRAM={free_gib:.2f} GiB (< {min_cuda_gib:.1f} GiB); "
                f"checking secondary burst worker before B850M CPU fallback.",
                flush=True,
            )

    ep = None if priority == "local_only" else RemoteWorkerEndpoint.from_file(get_runtime_endpoint_path())
    last_remote_err: Exception | None = None
    if ep is not None:
        max_attempts = 3 if requires_cosy3 else 1
        for attempt in range(1, max_attempts + 1):
            try:
                client = RTX6000WorkerClient(ep, timeout=12.0)
                client.health()
                client = RTX6000WorkerClient(ep)
                remote_pack = _ensure_remote_voice_pack(client, local_pack, brand_id=bid)
                remote_job_dir = f"runs/{run_dir.name}/tts"
                req_data = {
                    "voice_pack_dir": remote_pack,
                    "allow_f5_fallback": allow_f5_fallback,
                    "segments": segments_req,
                }
                local_req_file.write_text(json.dumps(req_data, ensure_ascii=False, indent=2), encoding="utf-8")

                client.upload_file(REPO_ROOT / "scripts/rtx6000_gpu_engine.py", "scripts/rtx6000_gpu_engine.py")
                client.upload_file(REPO_ROOT / "src/unicorn_roar/voice/tw_pronunciation.py", "src/unicorn_roar/voice/tw_pronunciation.py")
                client.upload_file(local_req_file, f"{remote_job_dir}/tts_req.json")
                py_bin = ".venv/bin/python"
                if requires_cosy3:
                    env_chk = client.exec_sync(
                        "test -x .venv_cosy3/bin/python && test -f Fun-CosyVoice3-0.5B-2512/hift.pt && echo COSY3_OK || echo F5_ONLY"
                    )
                    if "COSY3_OK" in env_chk.get("stdout", ""):
                        py_bin = ".venv_cosy3/bin/python"
                    elif not allow_f5_fallback:
                        raise RuntimeError(
                            "Remote worker is missing `.venv_cosy3` or `Fun-CosyVoice3-0.5B-2512/hift.pt` required for CosyVoice3 pack!"
                        )
                jid = client.submit_job(
                    f"{py_bin} scripts/rtx6000_gpu_engine.py --task synthesize_voice "
                    f"--req {remote_job_dir}/tts_req.json --out {remote_job_dir}/out",
                    job_id=f"tts_{run_dir.name}",
                )
                info = client.wait_job(jid, poll_interval=3.0, timeout=1200.0)
                if info.get("rc") != 0:
                    raise RuntimeError(f"RTX6000 TTS failed: {info.get('log_tail', '')[-1500:]}")

                local_res_json = audio_out_dir / "tts_results.json"
                client.download_file(f"{remote_job_dir}/out/tts_results.json", local_res_json)
                res_data = json.loads(local_res_json.read_text(encoding="utf-8"))
                by_id = {}
                for seg in res_data["segments"]:
                    wav_name = seg["file"]
                    local_wav = audio_out_dir / wav_name
                    client.download_file(f"{remote_job_dir}/out/{wav_name}", local_wav)
                    seg["local_path"] = str(local_wav)
                    by_id[seg["id"]] = seg
                client.exec_sync(f"rm -rf {remote_job_dir}")
                return by_id
            except Exception as exc:
                last_remote_err = exc
                if attempt < max_attempts:
                    time.sleep(2.5 * attempt)
                else:
                    print(f"[WARN] Secondary RTX PRO 6000 TTS unavailable ({exc}).", file=sys.stderr)

    if requires_cosy3 and not allow_f5_fallback and not _has_local_cosy3_runtime():
        raise RuntimeError(
            f"Brand '{bid}' requires Fun-CosyVoice3 (`hedgehog_cosy3_spk2info.pt`), remote worker failed ({last_remote_err}), "
            f"and local CosyVoice3 runtime is not installed. Refusing to silently fall back to vanilla F5-TTS! "
            f"(Set UNICORN_ALLOW_F5_FALLBACK=1 only if you intentionally want F5 fallback.)"
        )

    # Single dedicated PyTorch synthesis process (avoids GPU VRAM contention on B850M 16GB & macOS MPS)
    return _run_local_tts_engine(
        local_pack, allow_f5_fallback, segments_req, local_req_file, audio_out_dir, requires_cosy3
    )
