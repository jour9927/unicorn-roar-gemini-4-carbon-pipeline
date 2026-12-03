#!/usr/bin/env bash
# Unattended Production Launcher for 獨角獸那麼叫 (@unicorn-roar) & 刺蝟不買單 (@hedgehog-audit)
# Primary Controller: B850M (100.100.230.119, RTX 5070 Ti + native agy CLI + Telegram upload credentials).
# When invoked on Alan Hub (macOS), automatically forwards the entire workload to B850M.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST_LC="$(hostname | tr '[:upper:]' '[:lower:]')"

# If NOT on B850M and not forced local, forward ALL heavy + light + upload work to B850M
if [[ "${UNICORN_FORCE_LOCAL:-0}" != "1" && "${HOST_LC}" != *b850* && "${HOST_LC}" != *alan-eagle* ]]; then
  echo "[B850M-PRIMARY] Forwarding unattended production to B850M primary controller..."
  FWD_ARGS=""
  for arg in "$@"; do
    FWD_ARGS+=" $(printf '%q' "${arg}")"
  done
  exec "${SCRIPT_DIR}/b850_ssh.sh" "cd /home/alan-eagle/unicorn-roar-gemini4carbon && ./scripts/run_unattended_daemon.sh${FWD_ARGS}"
fi

cd "${REPO_ROOT}"
export PATH="$HOME/.local/bin:$PATH"
if [[ -f "$HOME/.config/unicorn-roar/env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$HOME/.config/unicorn-roar/env"
  set +a
fi
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

mkdir -p logs
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/unattended_${TS}.log"

echo "[${TS}] Starting B850M primary unattended production..." | tee -a "${LOG_FILE}"
"${REPO_ROOT}/.venv/bin/unicorn-roar" run "$@" 2>&1 | tee -a "${LOG_FILE}"
echo "[$(date +%Y%m%d_%H%M%S)] B850M production finished successfully." | tee -a "${LOG_FILE}"
