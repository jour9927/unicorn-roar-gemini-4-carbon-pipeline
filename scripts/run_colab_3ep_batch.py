#!/usr/bin/env python3
"""Local-First Orchestrator for 3-Episode B850-Parity Production on High-Speed Colab RTX PRO 6000.

Architecture:
1. Local-First Persistence (`優先放本機`):
   - All source code & orchestrator scripts live on local disk first (`/Users/alan_dingchaoliao/Downloads/獨角獸那麼叫`).
   - Immediately syncs `00_winner.json`, `01_topic_candidates.json`, `02_research_dossier.json`,
     `llm_passes_out.json`, `03_episode_blueprint.json`, `06_run_summary.json`, and SHA256-verified
     `long_episode_1080p.mp4` + `short_promo_1080x1920.mp4` + `.srt` + `.txt` back to local
     `runs/hedgehog_audit/<run_id>/` after each stage/episode so zero work is lost if Colab disconnects.
2. High-Speed Colab RTX PRO 6000 Execution (`用高速節點做所有活`):
   - Isolated workspace `/content/unicorn_roar_g4c` on port `19777` (zero interference with sibling cells).
   - Runs Topic Radar + 15-source Web Crawler + Blueprint Assembly + Studio 50:50 Taiwanese CosyVoice3 TTS +
     24-Step SDXL + 75-clip HD Video B-Roll + Headless Chromium Evidence Cards + 48-core Blackwell `h264_nvenc`.
   - Uses B850's flagship `Gemini 4 Hydrogen` (`gemini-4-hydrogen-high`) for 6-Act script passes (with
     automatic fallback to RTX PRO 6000 `Qwen2.5-32B-Instruct-bnb-4bit`).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from unicorn_roar.config import (
    get_brand_runs_dir,
    get_runtime_endpoint_path,
    set_active_brand,
)
from unicorn_roar.discovery.topic_radar import TopicCandidate
from unicorn_roar.discovery.web_crawler import ResearchDossier
from unicorn_roar.remote.rtx6000_client import RTX6000WorkerClient, RemoteWorkerEndpoint
from unicorn_roar.scriptwriter.generator import (
    _build_six_act_passes,
    _execute_passes_gemini4_hydrogen,
    load_distilled_playbook,
)


def _upload_chunked(
    client: RTX6000WorkerClient,
    data: bytes,
    remote_rel_path: str,
    chunk_bytes: int = 1_800_000,
) -> None:
    total = len(data)
    sha_expected = hashlib.sha256(data).hexdigest()
    chk = client.exec_sync(f"test -f {remote_rel_path} && sha256sum {remote_rel_path} || true")
    if sha_expected in (chk.get("stdout") or ""):
        print(f"  [Cache Hit] {remote_rel_path} already matches SHA256 ({total / (1024*1024):.2f} MB)", flush=True)
        return

    if total <= chunk_bytes:
        client.upload_bytes(data, remote_rel_path)
        return

    n_parts = (total + chunk_bytes - 1) // chunk_bytes
    part_dir = f"{remote_rel_path}.parts"
    client.exec_sync(f"rm -rf {part_dir} && mkdir -p {part_dir}")
    for idx in range(n_parts):
        sl = data[idx * chunk_bytes : (idx + 1) * chunk_bytes]
        for attempt in range(4):
            try:
                client.upload_bytes(sl, f"{part_dir}/p_{idx:04d}")
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"    [retry upload {remote_rel_path} {idx+1}/{n_parts}: {exc}]", flush=True)
                time.sleep(1.5)
    res = client.exec_sync(
        f"mkdir -p $(dirname {remote_rel_path}) && cat {part_dir}/p_* > {remote_rel_path} && "
        f"rm -rf {part_dir} && sha256sum {remote_rel_path}",
        timeout=90.0,
    )
    if sha_expected not in (res.get("stdout") or ""):
        raise RuntimeError(f"SHA256 mismatch uploading {remote_rel_path}: {res}")
    print(f"  ✓ Uploaded & verified {remote_rel_path} ({total / (1024*1024):.2f} MB)", flush=True)


def _open_extra_https_tunnels(client: RTX6000WorkerClient, count: int = 3) -> tuple[list[str], list[int]]:
    """Spawn `count` temporary isolated HTTPS 443 tunnels to `127.0.0.1:<port>` for x4 multi-channel pullback."""
    port = client.endpoint.port
    script = f"""python3 - <<'PY'
import json, os, re, subprocess, time
from pathlib import Path

work = Path("{client.endpoint.work}")
cf_bin = work / "bin" / "unicorn_roar_cf_{port}"
empty_cf = work / "empty_cf.yml"
if not cf_bin.exists():
    print(json.dumps({{"urls": [], "pids": []}}))
    raise SystemExit(0)
if not empty_cf.exists():
    empty_cf.write_text("")

cf_env = dict(os.environ)
cf_env["HOME"] = str(work)
pids = []
logs = []
for i in range({count}):
    lg = work / f"tmp_dl_cf_{{i}}.log"
    lg.write_text("")
    p = subprocess.Popen(
        [str(cf_bin), "tunnel", "--config", str(empty_cf), "--protocol", "http2", "--no-autoupdate", "--url", "http://127.0.0.1:{port}"],
        cwd=str(work),
        stdin=subprocess.DEVNULL,
        stdout=lg.open("wb"),
        stderr=subprocess.STDOUT,
        env=cf_env,
        start_new_session=True,
    )
    pids.append(p.pid)
    logs.append(lg)

pat = re.compile(r"https://[a-z0-9-]+\\.trycloudflare\\.com")
urls = [""] * len(logs)
for _ in range(36):
    time.sleep(0.5)
    ready = 0
    for idx, lg in enumerate(logs):
        txt = lg.read_text(errors="ignore") if lg.exists() else ""
        m = pat.search(txt)
        if m and "Registered" in txt:
            urls[idx] = m.group(0)
            ready += 1
    if ready == len(logs):
        break

alive_urls = [u for u in urls if u]
print(json.dumps({{"urls": alive_urls, "pids": pids}}))
PY"""
    try:
        res = client.exec_sync(script, timeout=45.0)
        lines = [ln.strip() for ln in (res.get("stdout") or "").splitlines() if ln.strip().startswith("{")]
        if lines:
            data = json.loads(lines[-1])
            return list(data.get("urls") or []), [int(x) for x in (data.get("pids") or [])]
    except Exception as exc:
        print(f"    [extra-tunnels fallback to 1x primary: {exc}]", flush=True)
    return [], []


def _close_extra_https_tunnels(client: RTX6000WorkerClient, pids: list[int]) -> None:
    if not pids:
        return
    pid_str = " ".join(str(int(p)) for p in pids)
    try:
        client.exec_sync(
            f"kill {pid_str} 2>/dev/null || true; rm -f {client.endpoint.work}/tmp_dl_cf_*.log",
            timeout=20.0,
        )
    except Exception:
        pass


def _download_chunked(
    client: RTX6000WorkerClient,
    remote_rel_path: str,
    local_path: Path,
    chunk_mb: int = 8,
    max_workers: int = 16,
    multi_tunnels: int = 4,
) -> Path:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import httpx

    local_path.parent.mkdir(parents=True, exist_ok=True)
    meta = client.exec_sync(f"stat -c '%s' {remote_rel_path} && sha256sum {remote_rel_path}")
    lines = [ln.strip() for ln in (meta.get("stdout") or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Remote file missing or unreadable: {remote_rel_path} -> {meta}")
    size_bytes = int(lines[0])
    expected_sha = lines[1].split()[0]

    if local_path.exists() and local_path.stat().st_size == size_bytes:
        if hashlib.sha256(local_path.read_bytes()).hexdigest() == expected_sha:
            return local_path

    if size_bytes <= chunk_mb * 1024 * 1024:
        for attempt in range(4):
            try:
                client.download_file(remote_rel_path, local_path)
                if hashlib.sha256(local_path.read_bytes()).hexdigest() == expected_sha:
                    return local_path
            except Exception:
                time.sleep(1.5)

    part_dir = f"{remote_rel_path}.dlparts"
    res = client.exec_sync(
        f"rm -rf {part_dir} && mkdir -p {part_dir} && "
        f"split -b {chunk_mb}m -d -a 4 {remote_rel_path} {part_dir}/c_ && ls -1 {part_dir}",
        timeout=120.0,
    )
    part_names = sorted(
        ln.strip() for ln in (res.get("stdout") or "").splitlines() if ln.strip().startswith("c_")
    )
    local_parts_dir = local_path.parent / f".tmp_{local_path.name}.parts"
    local_parts_dir.mkdir(parents=True, exist_ok=True)

    tunnel_urls = [client.endpoint.url.rstrip("/")]
    extra_pids: list[int] = []
    if multi_tunnels > 1 and size_bytes >= 50 * 1024 * 1024:
        extra_urls, extra_pids = _open_extra_https_tunnels(client, count=multi_tunnels - 1)
        for u in extra_urls:
            if u.rstrip("/") not in tunnel_urls:
                tunnel_urls.append(u.rstrip("/"))
        if len(tunnel_urls) > 1:
            print(
                f"    [x{len(tunnel_urls)} HTTPS 443 Channels] Active for {local_path.name} ({size_bytes/(1024*1024):.1f} MB)",
                flush=True,
            )

    t0 = time.time()
    workers = max(1, min(max_workers, len(part_names)))
    headers = {"Authorization": f"Bearer {client.endpoint.token}"}
    clients_pool = [
        httpx.Client(
            timeout=180.0,
            headers=headers,
            limits=httpx.Limits(max_connections=max(8, workers), max_keepalive_connections=max(6, workers // len(tunnel_urls) + 2)),
        )
        for _ in tunnel_urls
    ]

    try:
        def _fetch_one(item: tuple[int, str]) -> tuple[str, int]:
            idx, pname = item
            dst_p = local_parts_dir / pname
            for attempt in range(6):
                ch_i = (idx + attempt) % len(tunnel_urls)
                if attempt >= 4:
                    ch_i = 0  # Always fall back to verified primary tunnel on late retries
                hc = clients_pool[ch_i]
                base_url = f"{tunnel_urls[ch_i]}/download"
                try:
                    with hc.stream("GET", base_url, params={"path": f"{part_dir}/{pname}"}) as resp:
                        resp.raise_for_status()
                        with dst_p.open("wb") as fh:
                            written = 0
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                fh.write(chunk)
                                written += len(chunk)
                    return pname, written
                except Exception as exc:
                    if attempt == 5:
                        raise RuntimeError(f"Failed downloading {pname} after 6 attempts: {exc}") from exc
                    time.sleep(1.0 * (attempt + 1))
            raise RuntimeError(f"Unreachable retry exit for {pname}")

        done_cnt = 0
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fetch_one, (i, pn)) for i, pn in enumerate(part_names)]
            for fut in as_completed(futs):
                _, n_b = fut.result()
                done_cnt += 1
                total_bytes += n_b
                if done_cnt % 16 == 0 or done_cnt == len(part_names):
                    mbps = (total_bytes / (1024 * 1024)) / max(time.time() - t0, 0.1)
                    print(
                        f"    pulled {local_path.name}: {done_cnt}/{len(part_names)} slices "
                        f"({len(tunnel_urls)}x HTTPS / {workers}x parallel, {mbps:.1f} MB/s)",
                        flush=True,
                    )
    finally:
        for hc in clients_pool:
            try:
                hc.close()
            except Exception:
                pass
        _close_extra_https_tunnels(client, extra_pids)

    tmp_out = local_path.parent / f".tmp_{local_path.name}.download"
    h = hashlib.sha256()
    with tmp_out.open("wb") as out_fh:
        for pname in part_names:
            pf = local_parts_dir / pname
            raw_slice = pf.read_bytes()
            out_fh.write(raw_slice)
            h.update(raw_slice)
            pf.unlink(missing_ok=True)
    try:
        local_parts_dir.rmdir()
    except OSError:
        pass
    client.exec_sync(f"rm -rf {part_dir}")
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch downloading {remote_rel_path}: {actual_sha} != {expected_sha}")
    tmp_out.replace(local_path)
    return local_path


def _build_repo_sync_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for top_file in ("pyproject.toml", "README.md"):
            p = REPO_ROOT / top_file
            if p.is_file():
                tf.add(str(p), arcname=top_file)

        for folder in ("src", "scripts"):
            for p in sorted((REPO_ROOT / folder).rglob("*")):
                if "__pycache__" in p.parts or p.name.startswith("."):
                    continue
                if p.is_file():
                    tf.add(str(p), arcname=str(p.relative_to(REPO_ROOT)))

        # Configs (excluding local SSH mesh & tunnel endpoints)
        for p in sorted((REPO_ROOT / "config").rglob("*")):
            if p.name in ("ssh_tailscale_mesh.conf", "runtime_endpoints.json") or p.name.startswith("."):
                continue
            if p.is_file():
                tf.add(str(p), arcname=str(p.relative_to(REPO_ROOT)))

        # Reference channel metadata JSONs for Topic Radar 300+ title deduplication
        for p in sorted((REPO_ROOT / "reference_channel").glob("*.json")):
            if p.is_file():
                tf.add(str(p), arcname=str(p.relative_to(REPO_ROOT)))

        # Distilled playbook + reaction meme pack + Brand 2 watermark & lightweight voice pack files
        for asset_sub in ("assets/script_distillation", "assets/meme_pack"):
            base_p = REPO_ROOT / asset_sub
            if base_p.exists():
                for p in sorted(base_p.rglob("*")):
                    if p.is_file() and not p.name.startswith("."):
                        tf.add(str(p), arcname=str(p.relative_to(REPO_ROOT)))

        wm_p = REPO_ROOT / "assets/brands/hedgehog_audit/corner_watermark.png"
        if wm_p.is_file():
            tf.add(str(wm_p), arcname=str(wm_p.relative_to(REPO_ROOT)))

        vp_dir = REPO_ROOT / "assets/brands/hedgehog_audit/voice_pack"
        for p in sorted(vp_dir.glob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            # Upload >15MB weights separately via chunked SHA256 uploader
            if p.stat().st_size > 15 * 1024 * 1024:
                continue
            tf.add(str(p), arcname=str(p.relative_to(REPO_ROOT)))

        # Past episode blueprints for Topic Radar cross-brand deduplication
        runs_dir = REPO_ROOT / "runs"
        if runs_dir.exists():
            for bp in sorted(runs_dir.glob("**/03_episode_blueprint.json")):
                tf.add(str(bp), arcname=str(bp.relative_to(REPO_ROOT)))

    return buf.getvalue()


def _wait_remote_job_streaming(client: RTX6000WorkerClient, jid: str, timeout: float = 3600.0) -> dict[str, Any]:
    last_line_count = 0
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            info = client.get_job(jid, tail=24000)
            lines = (info.get("log_tail") or "").splitlines()
            if len(lines) > last_line_count:
                for ln in lines[max(last_line_count, len(lines) - 40) :]:
                    print(f"  [RTX6000] {ln}", flush=True)
                last_line_count = len(lines)
            if info.get("status") in ("done", "failed"):
                if info.get("rc") != 0:
                    raise RuntimeError(
                        f"Remote job `{jid}` failed (rc={info.get('rc')}):\n{(info.get('log_tail') or '')[-3500:]}"
                    )
                return info
        except RuntimeError:
            raise
        except Exception as poll_exc:
            print(f"  [poll transient on {jid}: {poll_exc}]", flush=True)
        time.sleep(4.0)
    raise TimeoutError(f"Remote job `{jid}` timed out after {timeout}s")


def sync_code_and_assets_to_colab(client: RTX6000WorkerClient) -> None:
    print("[Sync] Packing local codebase, Brand 2 assets, meme pack & deduplication blueprints...", flush=True)
    tar_bytes = _build_repo_sync_tarball()
    _upload_chunked(client, tar_bytes, "_sync_bundle.tar.gz")
    client.exec_sync("tar -xzf _sync_bundle.tar.gz && rm -f _sync_bundle.tar.gz", timeout=90.0)

    lora_path = REPO_ROOT / "assets/brands/hedgehog_audit/voice_pack/cosy3_llm_tw5050_lora.pt"
    if not lora_path.is_file():
        raise FileNotFoundError(f"Missing Taiwanese 50:50 LoRA weight at {lora_path}")
    _upload_chunked(
        client,
        lora_path.read_bytes(),
        "assets/brands/hedgehog_audit/voice_pack/cosy3_llm_tw5050_lora.pt",
    )


def provision_colab_stack(client: RTX6000WorkerClient) -> dict[str, Any]:
    sync_code_and_assets_to_colab(client)

    setup_sh = r"""#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/5] Preparing Python 3.11 + Blackwell cu128 Environment (.venv_cosy3) ==="
if [[ ! -x .venv_cosy3/bin/python ]]; then
  uv venv --python 3.11 .venv_cosy3
fi
ln -sfn .venv_cosy3 .venv

if ! .venv_cosy3/bin/python -c "import torch, torchaudio; assert torch.cuda.is_available()" 2>/dev/null; then
  uv pip install --python .venv_cosy3/bin/python \
    torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
fi

echo "=== [2/5] Installing Pipeline + CosyVoice3 + SDXL + Playwright Packages ==="
uv pip install --python .venv_cosy3/bin/python \
  "transformers==4.57.6" "diffusers==0.35.2" accelerate bitsandbytes safetensors huggingface_hub \
  hyperpyyaml conformer omegaconf hydra-core inflect lightning onnxruntime wetext pypinyin \
  gdown matplotlib librosa scipy scikit-learn einops x-transformers openai-whisper tiktoken \
  modelscope kaldifst ruamel.yaml wget pyarrow tensorboard pyworld \
  httpx pydantic pyyaml beautifulsoup4 lxml readability-lxml playwright Pillow numpy soundfile \
  opencc-python-reimplemented rich cn2an pyloudnorm rjieba

uv pip install --python .venv_cosy3/bin/python -e . --no-deps

echo "=== [3/5] Installing Headless Chromium for Evidence Card Renderer ==="
export PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright
if ! .venv_cosy3/bin/python -c "from unicorn_roar.visuals.chrome_cards import _resolve_chrome_executable; assert _resolve_chrome_executable()" 2>/dev/null; then
  .venv_cosy3/bin/playwright install chromium
fi
if ! .venv_cosy3/bin/python -c "
from playwright.sync_api import sync_playwright
from unicorn_roar.visuals.chrome_cards import _resolve_chrome_executable
exe = _resolve_chrome_executable()
assert exe
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=exe, headless=True, args=['--no-sandbox', '--disable-dev-shm-usage'])
    b.close()
" 2>/dev/null; then
  apt-get -o DPkg::Lock::Timeout=180 update -qq
  DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=180 install -y -qq \
    libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libdrm2 \
    libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libasound2t64 libpango-1.0-0 libcairo2
fi

echo "=== [4/5] Setting up Fun-CosyVoice3-0.5B-2512 + CosyVoice Repo ==="
if [[ ! -f cosyvoice_repo/cosyvoice/cli/cosyvoice.py ]]; then
  rm -rf cosyvoice_repo
  git clone --recursive --depth 1 https://github.com/FunAudioLLM/CosyVoice.git cosyvoice_repo
fi

if [[ ! -f Fun-CosyVoice3-0.5B-2512/hift.pt ]]; then
  .venv_cosy3/bin/python -c '
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    local_dir="Fun-CosyVoice3-0.5B-2512",
    ignore_patterns=["llm.rl.pt"],
)
print("Fun-CosyVoice3-0.5B-2512 downloaded cleanly (excluding Mainland llm.rl.pt)!")
'
fi
rm -f Fun-CosyVoice3-0.5B-2512/llm.rl.pt

echo "=== [5/5] Running 5-Point Hardware & B850-Parity Smoke Verification ==="
.venv_cosy3/bin/python -c '
import json, torch
from pathlib import Path
from unicorn_roar.composer.video_composer import _nvenc_available
from unicorn_roar.visuals.chrome_cards import _resolve_chrome_executable
from unicorn_roar.visuals.image_gen import load_cjk_font

assert torch.cuda.is_available(), "CUDA unavailable"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) @ torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
font = load_cjk_font(56, bold=True)
chrome_bin = _resolve_chrome_executable()
nvenc_ok = _nvenc_available()
assert chrome_bin, "Chrome executable missing"
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path=chrome_bin, headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
    pg = br.new_page(viewport={"width": 640, "height": 360})
    pg.set_content("<html><body><h1>刺蝟不買單</h1></body></html>")
    br.close()
assert nvenc_ok, "NVENC unavailable"
assert Path("Fun-CosyVoice3-0.5B-2512/hift.pt").is_file(), "CosyVoice3 hift.pt missing"
assert Path("assets/brands/hedgehog_audit/voice_pack/cosy3_llm_tw5050_lora.pt").is_file(), "tw5050 LoRA missing"
print("STACK_VERIFY_OK=" + json.dumps({
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "chrome": chrome_bin,
    "nvenc": nvenc_ok,
    "font_path": getattr(font, "path", "ok"),
}, ensure_ascii=False))
'
"""
    client.upload_bytes(setup_sh.encode("utf-8"), "_setup_b850_stack.sh")
    jid = f"setup_stack_{int(time.time())}"
    print(f"[Provision] Launching `{jid}` on Colab RTX PRO 6000...", flush=True)
    client.submit_job("bash _setup_b850_stack.sh", job_id=jid)
    info = _wait_remote_job_streaming(client, jid, timeout=1800.0)
    return {"ok": True, "elapsed": info.get("elapsed")}


def produce_episode_on_colab(
    client: RTX6000WorkerClient,
    run_id: str,
    brand: str = "hedgehog_audit",
    pillar: str | None = None,
    exclude_pillars: list[str] | None = None,
    scale: float = 0.86,
) -> dict[str, Any]:
    bid = set_active_brand(brand)
    local_run_dir = get_brand_runs_dir(bid) / run_id
    local_run_dir.mkdir(parents=True, exist_ok=True)
    remote_run_rel = f"runs/{bid}/{run_id}"

    # Ensure latest local scripts & prior episode blueprints are synced so Topic Radar deduplicates cleanly
    sync_code_and_assets_to_colab(client)

    # 1. Discover & Crawl on Colab High-Speed Node
    excl_arg = f"--exclude-pillars {','.join(exclude_pillars)}" if exclude_pillars else ""
    pil_arg = f"--pillar {pillar}" if pillar else ""
    crawl_jid = f"crawl_{run_id}_{int(time.time())}"
    crawl_cmd = (
        f".venv_cosy3/bin/python scripts/colab_episode_runner.py "
        f"--stage discover_crawl --brand {bid} --run-id {run_id} {pil_arg} {excl_arg}"
    )
    print(f"\n=== [{run_id}] Stage 1+2: Autonomous Topic Radar & 15-Source Crawl on Colab ===", flush=True)
    client.submit_job(crawl_cmd, job_id=crawl_jid)
    _wait_remote_job_streaming(client, crawl_jid, timeout=600.0)

    for fn in ("00_winner.json", "01_topic_candidates.json", "02_research_dossier.json"):
        _download_chunked(client, f"{remote_run_rel}/{fn}", local_run_dir / fn)

    winner = TopicCandidate.model_validate_json((local_run_dir / "00_winner.json").read_text(encoding="utf-8"))
    dossier = ResearchDossier.model_validate_json((local_run_dir / "02_research_dossier.json").read_text(encoding="utf-8"))
    print(
        f"  ✓ Synced Topic [{winner.pillar}]: {winner.proposed_title} ({len(dossier.citations)} citations)",
        flush=True,
    )

    # 2. B850-Parity Flagship 6-Act Scriptwriting (`Gemini 4 Hydrogen` primary; RTX PRO 6000 32B automatic fallback)
    local_passes_out = local_run_dir / "temp" / "llm_passes_out.json"
    if not local_passes_out.exists():
        print(f"=== [{run_id}] Stage 3a: Gemini 4 Hydrogen Flagship 6-Act Scriptwriting ===", flush=True)
        try:
            playbook = load_distilled_playbook()
            passes = _build_six_act_passes(winner, dossier, playbook, scale_factor=scale)
            _execute_passes_gemini4_hydrogen(passes, local_run_dir)
        except Exception as exc_h4:
            print(
                f"  [WARN] Gemini 4 Hydrogen encountered error ({exc_h4}); "
                f"letting Colab RTX PRO 6000 run Qwen2.5-32B-Instruct-bnb-4bit natively!",
                flush=True,
            )

    if local_passes_out.exists():
        _upload_chunked(client, local_passes_out.read_bytes(), f"{remote_run_rel}/temp/llm_passes_out.json")

    # 3. Full GPU + 48-Core NVENC Production on Colab RTX PRO 6000 (Blueprint + CosyVoice3 50:50 + SDXL + Chrome + NVENC)
    render_jid = f"render_{run_id}_{int(time.time())}"
    render_cmd = (
        f"MPLBACKEND=Agg UNICORN_IS_B850=1 UNICORN_COMPUTE_PRIORITY=local_only "
        f"UNICORN_TTS_WORKERS=4 UNICORN_COMPOSE_WORKERS=10 "
        f".venv_cosy3/bin/python scripts/colab_episode_runner.py "
        f"--stage render_episode --brand {bid} --run-id {run_id} --scale {scale}"
    )
    print(f"=== [{run_id}] Stage 3b+4+5+6: Full RTX PRO 6000 TTS + SDXL + Chrome + NVENC Render ===", flush=True)
    client.submit_job(render_cmd, job_id=render_jid)
    _wait_remote_job_streaming(client, render_jid, timeout=3600.0)

    # 4. Immediate Local-First Pullback with SHA256 Verification
    print(f"=== [{run_id}] Pulling Completed Episode & MP4 Masters to Local Disk (SHA256 Verified) ===", flush=True)
    pull_files = [
        "03_episode_blueprint.json",
        "06_run_summary.json",
        "audio/tts_results.json",
        "output/long_episode.zh-TW.srt",
        "output/short_promo.zh-TW.srt",
        "output/youtube_long_description.txt",
        "output/youtube_short_description.txt",
        "output/long_episode_1080p.mp4",
        "output/short_promo_1080x1920.mp4",
    ]
    for rel_f in pull_files:
        dst = local_run_dir / rel_f
        _download_chunked(client, f"{remote_run_rel}/{rel_f}", dst)
        sz_mb = dst.stat().st_size / (1024 * 1024)
        print(f"  ✓ Saved locally: {rel_f} ({sz_mb:.2f} MB)", flush=True)

    # Fix run_dir & output paths inside local 06_run_summary.json so local tools/Telegram point to local disk!
    summary_path = local_run_dir / "06_run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["run_dir"] = str(local_run_dir)
    summary["outputs"]["long_video_path"] = str(local_run_dir / "output/long_episode_1080p.mp4")
    summary["outputs"]["long_srt_path"] = str(local_run_dir / "output/long_episode.zh-TW.srt")
    summary["outputs"]["short_video_path"] = str(local_run_dir / "output/short_promo_1080x1920.mp4")
    summary["outputs"]["short_srt_path"] = str(local_run_dir / "output/short_promo.zh-TW.srt")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provision-only", action="store_true")
    ap.add_argument("--episode-run-id", type=str, default=None)
    ap.add_argument("--brand", type=str, default="hedgehog_audit")
    ap.add_argument("--pillar", type=str, default=None)
    ap.add_argument("--exclude-pillars", type=str, default="")
    ap.add_argument("--scale", type=float, default=0.86)
    args = ap.parse_args()

    ep = RemoteWorkerEndpoint.from_file(get_runtime_endpoint_path())
    if ep is None:
        raise RuntimeError(f"Missing Colab worker endpoint in {get_runtime_endpoint_path()}")
    client = RTX6000WorkerClient(ep, timeout=120.0)
    h = client.health()
    print(
        f"[Colab Connected] {h.get('gpu')} | CPUs={h.get('cpus')} | FreeDisk={h.get('disk_free_gb')}GB",
        flush=True,
    )

    if args.provision_only:
        res = provision_colab_stack(client)
        print("PROVISION_DONE=" + json.dumps(res, ensure_ascii=False), flush=True)
        return

    if args.episode_run_id:
        excl = [x.strip() for x in args.exclude_pillars.split(",") if x.strip()]
        summary = produce_episode_on_colab(
            client=client,
            run_id=args.episode_run_id,
            brand=args.brand,
            pillar=args.pillar,
            exclude_pillars=excl,
            scale=args.scale,
        )
        print(
            "EPISODE_DONE="
            + json.dumps(
                {
                    "run_id": summary["run_id"],
                    "pillar": summary["selected_topic"]["pillar"],
                    "long_title": summary["long_title"],
                    "short_title": summary["short_title"],
                    "long_probe": summary["verification"]["long_probe"],
                    "short_probe": summary["verification"]["short_probe"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    # Full 3-episode sequential batch across 3 distinct pillars
    provision_colab_stack(client)
    used_pillars: list[str] = []
    batch_ids = ["hh_ep01", "hh_ep02", "hh_ep03"]
    all_summaries = []
    for rid in batch_ids:
        s = produce_episode_on_colab(
            client=client,
            run_id=rid,
            brand=args.brand,
            exclude_pillars=used_pillars,
            scale=args.scale,
        )
        used_pillars.append(s["selected_topic"]["pillar"])
        all_summaries.append(s)
    print("BATCH_ALL_3_DONE=" + json.dumps([s["run_id"] for s in all_summaries], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
