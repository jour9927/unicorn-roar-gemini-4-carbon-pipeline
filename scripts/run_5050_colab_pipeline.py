#!/usr/bin/env python3
"""Local-First Orchestrator for 50/50 Hybrid Voice Training on Temporary Colab RTX PRO 6000.

1. Keeps all scripts & raw authorized WAVs on local disk first (`assets/brands/hedgehog_audit/training_corpus/raw/`).
2. Uploads local `scripts/train_5050_hybrid_voice.py` & `tw_pronunciation.py`, plus chunk-safe (2MB) audio transfer
   so throttled SSH/Cloudflare tunnels never hit WriteTimeout.
3. Executes PyTorch `htdemucs` + `Whisper-large-v3-turbo` + `F5-TTS DiT` 50/50 fine-tuning + Dual-ODE fusion.
4. Immediately pulls ALL trained outputs (`hybrid_5050_dit_delta.pt`, 4 `anchor_*.wav` files,
   `voice_manifest.json`, `training_5050_report.json`, `voice_clone_smoke_test.wav`) back to local disk
   using chunk-safe transfer + SHA256 verification so zero data is lost if the temporary Colab runtime disconnects!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unicorn_roar.config import get_runtime_endpoint_path
from unicorn_roar.remote.rtx6000_client import RTX6000WorkerClient, RemoteWorkerEndpoint


def _upload_chunked(client: RTX6000WorkerClient, local_file: Path, remote_rel_path: str, chunk_bytes: int = 1_800_000) -> None:
    data = local_file.read_bytes()
    total = len(data)
    if total <= chunk_bytes:
        client.upload_bytes(data, remote_rel_path)
        return
    n_parts = (total + chunk_bytes - 1) // chunk_bytes
    part_Dir = f"{remote_rel_path}.parts"
    client.exec_sync(f"rm -rf {part_Dir} && mkdir -p {part_Dir}")
    for idx in range(n_parts):
        sl = data[idx * chunk_bytes : (idx + 1) * chunk_bytes]
        for attempt in range(4):
            try:
                client.upload_bytes(sl, f"{part_Dir}/p_{idx:04d}")
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"    [retry upload part {idx+1}/{n_parts}: {exc}]", flush=True)
                time.sleep(1.5)
        print(f"    uploaded part {idx+1}/{n_parts} ({len(sl)//1024} KB)", flush=True)
    sha_expected = hashlib.sha256(data).hexdigest()
    res = client.exec_sync(
        f"mkdir -p $(dirname {remote_rel_path}) && cat {part_Dir}/p_* > {remote_rel_path} && "
        f"rm -rf {part_Dir} && sha256sum {remote_rel_path}",
        timeout=60.0,
    )
    if sha_expected not in res.get("stdout", ""):
        raise RuntimeError(f"SHA256 mismatch uploading {remote_rel_path}: {res}")


def _download_chunked(client: RTX6000WorkerClient, remote_rel_path: str, local_path: Path, chunk_mb: int = 3) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    meta = client.exec_sync(f"stat -c '%s' {remote_rel_path} && sha256sum {remote_rel_path}")
    lines = [ln.strip() for ln in (meta.get("stdout") or "").splitlines() if ln.strip()]
    size_bytes = int(lines[0])
    expected_sha = lines[1].split()[0]

    if size_bytes <= chunk_mb * 1024 * 1024:
        for attempt in range(4):
            try:
                client.download_file(remote_rel_path, local_path)
                if hashlib.sha256(local_path.read_bytes()).hexdigest() == expected_sha:
                    return local_path
            except Exception:
                time.sleep(1.5)

    # Split into 3MB slices on remote and pull reliably
    part_dir = f"{remote_rel_path}.dlparts"
    res = client.exec_sync(
        f"rm -rf {part_dir} && mkdir -p {part_dir} && split -b {chunk_mb}m -d -a 4 {remote_rel_path} {part_dir}/c_ && ls -1 {part_dir}"
    )
    part_names = [ln.strip() for ln in (res.get("stdout") or "").splitlines() if ln.strip().startswith("c_")]
    buf = bytearray()
    tmp_part = local_path.parent / f".tmp_{local_path.name}.part"
    for idx, pname in enumerate(part_names):
        for attempt in range(4):
            try:
                client.download_file(f"{part_dir}/{pname}", tmp_part)
                buf.extend(tmp_part.read_bytes())
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"    [retry download part {idx+1}/{len(part_names)}: {exc}]", flush=True)
                time.sleep(1.5)
    tmp_part.unlink(missing_ok=True)
    client.exec_sync(f"rm -rf {part_dir}")
    actual_sha = hashlib.sha256(buf).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA256 mismatch downloading {remote_rel_path}: {actual_sha} != {expected_sha}")
    local_path.write_bytes(bytes(buf))
    return local_path


def run_remote_5050_training(steps: int = 240, max_utts: int = 48) -> dict:
    ep = RemoteWorkerEndpoint.from_file(get_runtime_endpoint_path())
    if ep is None:
        raise RuntimeError(f"No valid endpoint found in {get_runtime_endpoint_path()}")

    client = RTX6000WorkerClient(ep, timeout=120.0)
    health = client.health()
    print(f"[Connected] Remote GPU Worker online: {health.get('gpu')} | free_disk={health.get('disk_free_gb')}GB", flush=True)

    raw_dir = REPO_ROOT / "assets/brands/hedgehog_audit/training_corpus/raw"
    zhou_local = raw_dir / "zhou_zhenyu_iPU0cse9sSE.wav"
    liu_local = raw_dir / "liu_birong_-a8gYaC-oVc.wav"
    if not zhou_local.exists() or not liu_local.exists():
        raise FileNotFoundError(f"Missing local raw WAVs in {raw_dir}")

    remote_job_root = "hybrid_5050_job"
    print("[Upload] Syncing local training scripts to RTX PRO 6000...", flush=True)
    client.upload_file(REPO_ROOT / "scripts/train_5050_hybrid_voice.py", "scripts/train_5050_hybrid_voice.py")
    client.upload_file(REPO_ROOT / "src/unicorn_roar/voice/tw_pronunciation.py", "src/unicorn_roar/voice/tw_pronunciation.py")

    chk = client.exec_sync(
        f"test -s {remote_job_root}/raw/zhou.wav && test -s {remote_job_root}/raw/liu.wav && echo CACHED || echo NEED"
    )
    if "CACHED" not in chk.get("stdout", ""):
        print("[Corpus] Encoding 22-min 128kbps Opus lecture cores & uploading in 1.8MB chunks...", flush=True)
        tmp_z = raw_dir / "_upload_zhou_22m.ogg"
        tmp_l = raw_dir / "_upload_liu_22m.ogg"
        for src_w, dst_o in ((zhou_local, tmp_z), (liu_local, tmp_l)):
            if not dst_o.exists():
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", "45", "-t", "1320", "-i", str(src_w),
                        "-ar", "24000", "-ac", "1", "-c:a", "libopus", "-b:a", "128k", str(dst_o),
                    ],
                    check=True,
                )
        _upload_chunked(client, tmp_z, f"{remote_job_root}/raw/zhou.ogg")
        _upload_chunked(client, tmp_l, f"{remote_job_root}/raw/liu.ogg")
        client.exec_sync(
            f"ffmpeg -y -hide_banner -loglevel error -i {remote_job_root}/raw/zhou.ogg -ar 44100 -ac 1 {remote_job_root}/raw/zhou.wav && "
            f"ffmpeg -y -hide_banner -loglevel error -i {remote_job_root}/raw/liu.ogg -ar 44100 -ac 1 {remote_job_root}/raw/liu.wav",
            timeout=120.0,
        )

    jid = f"train_5050_{int(time.time())}"
    cmd = (
        f".venv_cosy3/bin/python scripts/train_5050_hybrid_voice.py "
        f"--zhou-wav {remote_job_root}/raw/zhou.wav "
        f"--liu-wav {remote_job_root}/raw/liu.wav "
        f"--cosy-repo cosyvoice_repo "
        f"--cosy-model-dir Fun-CosyVoice3-0.5B-2512 "
        f"--work-dir {remote_job_root}/work_studio "
        f"--out-pack-dir voice_pack_hedgehog_audit "
        f"--steps {steps} --max-utts {max_utts}"
    )
    print(f"[Submit] Launched RTX PRO 6000 Studio CosyVoice3 job `{jid}`", flush=True)
    client.submit_job(cmd, job_id=jid)

    last_line_count = 0
    deadline = time.time() + 2400.0
    while time.time() < deadline:
        try:
            info = client.get_job(jid, tail=16000)
            tail_lines = (info.get("log_tail") or "").splitlines()
            if len(tail_lines) > last_line_count:
                for ln in tail_lines[last_line_count:]:
                    print(f"  [RTX6000] {ln}", flush=True)
                last_line_count = len(tail_lines)
            if info.get("status") in ("done", "failed"):
                if info.get("rc") != 0:
                    raise RuntimeError(f"Remote 50/50 training failed (rc={info.get('rc')}):\n{info.get('log_tail', '')[-3000:]}")
                break
        except RuntimeError:
            raise
        except Exception as poll_exc:
            print(f"  [poll transient: {poll_exc}]", flush=True)
        time.sleep(5.0)

    local_pack = REPO_ROOT / "assets/brands/hedgehog_audit/voice_pack"
    local_pack.mkdir(parents=True, exist_ok=True)
    # Remove legacy degraded F5-TTS velocity-averaged delta if present
    (local_pack / "hybrid_5050_dit_delta.pt").unlink(missing_ok=True)

    files_to_pull = [
        "voice_manifest.json",
        "training_5050_report.json",
        "hedgehog_cosy3_spk2info.pt",
        "cosy3_llm_tw5050_lora.pt",
        "cosy3_flow_5050_delta.pt",
        "prompt_hybrid_5050_24k.wav",
        "anchor_hook_question.wav",
        "anchor_narrative_explain.wav",
        "anchor_satire_punch.wav",
        "anchor_short_energetic.wav",
        "voice_clone_smoke_test.wav",
    ]
    print("[Pullback] Downloading all Studio CosyVoice3 weights & 50/50 anchors to local disk with SHA256 verification...", flush=True)
    for fname in files_to_pull:
        dst = local_pack / fname
        _download_chunked(client, f"voice_pack_hedgehog_audit/{fname}", dst)
        print(f"  ✓ Verified & saved locally: {dst.name} ({dst.stat().st_size / 1024:.1f} KB)", flush=True)

    report = json.loads((local_pack / "training_5050_report.json").read_text(encoding="utf-8"))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--max-utts", type=int, default=90)
    args = p.parse_args()
    rep = run_remote_5050_training(steps=args.steps, max_utts=args.max_utts)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
