"""Central configuration, multi-brand profile resolution & B850M-primary compute routing."""
from __future__ import annotations

import os
import platform
import socket
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
BRANDS_CONFIG_DIR = CONFIG_DIR / "brands"
ASSETS_DIR = REPO_ROOT / "assets"
RUNS_DIR = REPO_ROOT / "runs"
REFERENCE_DIR = REPO_ROOT / "reference_channel"

B850_HOST = "100.100.230.119"
B850_USER = "alan-eagle"
B850_SSH_ALIAS = "b850"
B850_REPO_DIR = "/home/alan-eagle/unicorn-roar-gemini4carbon"
ALAN_HUB_REPO_DIR = "/Users/alan_dingchaoliao/Downloads/獨角獸那麼叫"

DEFAULT_BRAND = "unicorn_roar"

BRAND_ALIASES: dict[str, str] = {
    "unicorn_roar": "unicorn_roar",
    "unicorn-roar": "unicorn_roar",
    "@unicorn-roar": "unicorn_roar",
    "brand1": "unicorn_roar",
    "獨角獸那麼叫": "unicorn_roar",
    "hedgehog_audit": "hedgehog_audit",
    "hedgehog-audit": "hedgehog_audit",
    "@hedgehog-audit": "hedgehog_audit",
    "brand2": "hedgehog_audit",
    "刺蝟不買單": "hedgehog_audit",
}

_ACTIVE_BRAND: str = os.environ.get("UNICORN_BRAND", DEFAULT_BRAND).strip() or DEFAULT_BRAND


def list_available_brands() -> list[str]:
    brands = [DEFAULT_BRAND]
    if BRANDS_CONFIG_DIR.exists():
        for p in sorted(BRANDS_CONFIG_DIR.glob("*.yaml")):
            if p.stem not in brands:
                brands.append(p.stem)
    return brands


def resolve_brand_id(brand: str | None = None) -> str:
    raw = (brand if brand is not None else _ACTIVE_BRAND).strip()
    if not raw:
        return DEFAULT_BRAND
    bid = BRAND_ALIASES.get(raw, BRAND_ALIASES.get(raw.lower(), raw))
    if bid == DEFAULT_BRAND:
        return DEFAULT_BRAND
    brand_yaml = BRANDS_CONFIG_DIR / f"{bid}.yaml"
    if not brand_yaml.exists():
        avail = ", ".join(list_available_brands())
        raise ValueError(f"Unknown brand '{raw}'. Available brands: {avail}")
    return bid


def set_active_brand(brand: str | None) -> str:
    global _ACTIVE_BRAND
    resolved = resolve_brand_id(brand or DEFAULT_BRAND)
    _ACTIVE_BRAND = resolved
    os.environ["UNICORN_BRAND"] = resolved
    return resolved


def get_active_brand() -> str:
    return resolve_brand_id(None)


def load_channel_profile(brand: str | None = None) -> dict[str, Any]:
    bid = resolve_brand_id(brand)
    if bid == DEFAULT_BRAND:
        profile_path = CONFIG_DIR / "channel_profile.yaml"
    else:
        profile_path = BRANDS_CONFIG_DIR / f"{bid}.yaml"
    return yaml.safe_load(profile_path.read_text(encoding="utf-8"))


def get_runtime_endpoint_path() -> Path:
    return CONFIG_DIR / "runtime_endpoints.json"


def get_youtube_brand_dir(brand: str | None = None) -> Path:
    """Return per-brand isolated YouTube OAuth & schedule ledger directory.

    Defaults to `~/.config/unicorn-roar/youtube/<brand>/` (override root with `UNICORN_YT_CONFIG_DIR`).
    """
    bid = resolve_brand_id(brand)
    override_root = os.environ.get("UNICORN_YT_CONFIG_DIR", "").strip()
    base = Path(override_root).expanduser() if override_root else (Path.home() / ".config" / "unicorn-roar" / "youtube")
    return base / bid


def get_voice_pack_dir(brand: str | None = None) -> Path:
    bid = resolve_brand_id(brand)
    if bid == DEFAULT_BRAND:
        return ASSETS_DIR / "voice_clone" / "reference_pack"
    profile = load_channel_profile(bid)
    rel = profile.get("voice_pack_dir", f"assets/brands/{bid}/voice_pack")
    p = Path(rel)
    return p if p.is_absolute() else (REPO_ROOT / p)


def get_brand_runs_dir(brand: str | None = None) -> Path:
    bid = resolve_brand_id(brand)
    if bid == DEFAULT_BRAND:
        return RUNS_DIR
    profile = load_channel_profile(bid)
    sub = str(profile.get("runs_subdir") or bid).strip()
    return RUNS_DIR / sub


def get_corner_watermark_spec(brand: str | None = None) -> dict[str, Any] | None:
    bid = resolve_brand_id(brand)
    if bid == DEFAULT_BRAND:
        return None
    profile = load_channel_profile(bid)
    wm_cfg = (profile.get("branding") or {}).get("corner_watermark") or {}
    if not wm_cfg.get("enabled"):
        return None
    rel = wm_cfg.get("image_path")
    if not rel:
        return None
    img_path = Path(rel) if Path(rel).is_absolute() else (REPO_ROOT / rel)
    if not img_path.exists():
        return None
    return {
        "image_path": img_path,
        "opacity": float(wm_cfg.get("opacity", 0.82)),
        "long_size_px": int(wm_cfg.get("long_size_px", 88)),
        "long_margin_right": int(wm_cfg.get("long_margin_right", 28)),
        "long_margin_top": int(wm_cfg.get("long_margin_top", 22)),
        "short_size_px": int(wm_cfg.get("short_size_px", 76)),
        "short_margin_right": int(wm_cfg.get("short_margin_right", 22)),
        "short_margin_top": int(wm_cfg.get("short_margin_top", 18)),
    }


def is_b850_host() -> bool:
    """Return True when running natively on the B850M primary controller host."""
    override = os.environ.get("UNICORN_IS_B850", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    host = socket.gethostname().lower()
    if "b850" in host or "alan-eagle" in host:
        return True
    if platform.system() == "Linux" and Path(B850_REPO_DIR).exists():
        try:
            if REPO_ROOT.resolve() == Path(B850_REPO_DIR).resolve():
                return True
        except Exception:
            pass
    return False


def get_compute_priority() -> str:
    """Return compute routing priority: `b850_first` (default), `colab_first`, or `local_only`."""
    raw = os.environ.get("UNICORN_COMPUTE_PRIORITY", "b850_first").strip().lower()
    if raw in ("b850_first", "colab_first", "local_only"):
        return raw
    return "b850_first"


def get_b850_ssh_cmd() -> list[str]:
    """Return base SSH argv targeting the B850M primary controller over Tailscale."""
    ssh_cfg = CONFIG_DIR / "ssh_tailscale_mesh.conf"
    if ssh_cfg.exists():
        return ["ssh", "-F", str(ssh_cfg), "-o", "BatchMode=yes", B850_SSH_ALIAS]
    return ["ssh", "-o", "BatchMode=yes", f"{B850_USER}@{B850_HOST}"]


def get_cosy3_python_bin() -> Path | None:
    """Locate local isolated Fun-CosyVoice3 Python binary if installed."""
    candidates = [
        Path(os.environ["UNICORN_COSY3_PYTHON"]) if os.environ.get("UNICORN_COSY3_PYTHON") else None,
        REPO_ROOT / ".venv_cosy3" / "bin" / "python",
    ]
    for c in candidates:
        if c is not None and c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def get_breezy_python_bin() -> Path | None:
    """Locate local isolated MediaTek BreezyVoice-300M + g2pW Python binary if installed."""
    candidates = [
        Path(os.environ["UNICORN_BREEZY_PYTHON"]) if os.environ.get("UNICORN_BREEZY_PYTHON") else None,
        REPO_ROOT / ".venv_breezy" / "bin" / "python",
        REPO_ROOT / ".venv_cosy3" / "bin" / "python",
    ]
    for c in candidates:
        if c is not None and c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def load_project_env(extra_paths: list[Path] | None = None) -> dict[str, str]:
    """Load project credentials & PATH from `~/.config/unicorn-roar/env` and `REPO_ROOT/.env`.

    Uses `setdefault` so explicit caller environment variables always take precedence.
    Also guarantees `~/.local/bin` is on `PATH` so `agy` CLI works in non-interactive shells.
    """
    loaded: dict[str, str] = {}
    local_bin = str(Path.home() / ".local" / "bin")
    cur_path = os.environ.get("PATH", "")
    if local_bin not in cur_path.split(os.pathsep):
        os.environ["PATH"] = f"{local_bin}{os.pathsep}{cur_path}" if cur_path else local_bin

    env_files = [
        Path.home() / ".config" / "unicorn-roar" / "env",
        REPO_ROOT / ".env",
    ]
    if extra_paths:
        env_files.extend(extra_paths)

    for fp in env_files:
        if not fp.is_file():
            continue
        try:
            for raw_ln in fp.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                if ln.startswith("export "):
                    ln = ln[7:].strip()
                if "=" not in ln:
                    continue
                k, v = ln.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                if k and k not in os.environ:
                    os.environ[k] = v
                    loaded[k] = v
        except Exception:
            continue
    return loaded
