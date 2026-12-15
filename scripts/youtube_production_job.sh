#!/usr/bin/env bash
# Formal B850M Daily Unattended Production + Quota-Safe YouTube Publishing Job
# Invoked by systemd user timer (`hedgehog-audit-daily-prod.timer`) or manually on B850M.
# Isolation guarantees:
# - Uses per-brand flock so concurrent runs never overlap
# - Checks GPU free VRAM via read-only nvidia-smi and waits politely if sibling GPU jobs are active
# - Never touches or kills any non-project processes
# - Sends concise Telegram failure alert if any production stage fails
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BRAND="${1:-hedgehog_audit}"
SCALE="${UNICORN_PROD_SCALE:-0.90}"
PILLAR="${UNICORN_PROD_PILLAR:-}"
FORCE_PRODUCE=0
EXTRA_FLAGS=()
shift || true
for arg in "$@"; do
  if [[ "${arg}" == "--force-produce" ]]; then
    FORCE_PRODUCE=1
  else
    EXTRA_FLAGS+=("${arg}")
  fi
done

cd "${REPO_ROOT}"
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export PYTHONUNBUFFERED=1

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

mkdir -p "${REPO_ROOT}/logs"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${UNICORN_PROD_RUN_ID:-prod_${TS}}"
LOG_FILE="${REPO_ROOT}/logs/prod_${BRAND}_${TS}.log"
LOCK_FILE="/tmp/unicorn_roar_prod_${BRAND}.lock"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Another production job for ${BRAND} is already running; skipping." | tee -a "${LOG_FILE}"
  exit 0
fi

notify_failure() {
  local rc="$1"
  local tail_txt
  tail_txt="$(tail -n 22 "${LOG_FILE}" 2>/dev/null | head -c 1400 || true)"
  "${REPO_ROOT}/.venv/bin/python" "${REPO_ROOT}/scripts/youtube_queue_worker.py" alert \
    --brand "${BRAND}" \
    --level error \
    --title "每日無人值守產片失敗 (rc=${rc})" \
    --body "$(printf '• 批次：%s\n• 日誌：%s\n• 末段日誌：\n%s' "${RUN_ID}" "${LOG_FILE}" "${tail_txt}")" \
    --local >/dev/null 2>&1 || true
}

on_error() {
  local rc=$?
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: Production job failed with rc=${rc}" | tee -a "${LOG_FILE}"
  notify_failure "${rc}"
  exit "${rc}"
}
trap on_error ERR

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting formal unattended production: brand=${BRAND} run_id=${RUN_ID} scale=${SCALE}" | tee -a "${LOG_FILE}"

# Freshness buffer guard: keep topics timely on @unicorn-roar weekly cadence (default max 3 weeks stocked)
if [[ "${FORCE_PRODUCE}" -eq 0 ]]; then
  BUF_STATUS="$("${REPO_ROOT}/.venv/bin/python" - "${BRAND}" "${UNICORN_MAX_BUFFER_EPISODES:-}" <<'PY'
import json, sys
from unicorn_roar.delivery.youtube_uploader import count_unpublished_buffer_episodes
brand = sys.argv[1]
raw_max = sys.argv[2].strip()
max_ov = int(raw_max) if raw_max else None
info = count_unpublished_buffer_episodes(brand, max_buffer_override=max_ov)
print(json.dumps(info, ensure_ascii=False))
PY
)"
  SHOULD_PROD="$(printf '%s' "${BUF_STATUS}" | "${REPO_ROOT}/.venv/bin/python" -c 'import json,sys; print("1" if json.load(sys.stdin).get("should_produce") else "0")')"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Buffer check: ${BUF_STATUS}" | tee -a "${LOG_FILE}"
  if [[ "${SHOULD_PROD}" == "0" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Inventory buffer already healthy; skipping new episode render so future news topics remain timely (pass --force-produce to override)." | tee -a "${LOG_FILE}"
    exit 0
  fi
fi

# Polite read-only GPU VRAM guard: wait up to 20 min if another session is temporarily using VRAM
if command -v nvidia-smi >/dev/null 2>&1; then
  WAITED=0
  while true; do
    FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
    if [[ "${FREE_MIB:-0}" -ge 3500 ]]; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU VRAM check OK: ${FREE_MIB} MiB free." | tee -a "${LOG_FILE}"
      break
    fi
    if [[ "${WAITED}" -ge 1200 ]]; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU VRAM still low (${FREE_MIB} MiB free) after 20m wait; proceeding with pipeline VRAM guard." | tee -a "${LOG_FILE}"
      break
    fi
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Sibling GPU workload active (${FREE_MIB} MiB free < 3500 MiB); waiting 60s..." | tee -a "${LOG_FILE}"
    sleep 60
    WAITED=$((WAITED + 60))
  done
fi

CMD=(
  "${REPO_ROOT}/.venv/bin/unicorn-roar"
  run
  --brand "${BRAND}"
  --scale "${SCALE}"
  --run-id "${RUN_ID}"
  --upload
  --youtube-queue
  --sync-hub
  --local
)
if [[ -n "${PILLAR}" ]]; then
  CMD+=(--pillar "${PILLAR}")
fi
if [[ ${#EXTRA_FLAGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_FLAGS[@]}")
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Exec: ${CMD[*]}" | tee -a "${LOG_FILE}"
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
rm -rf "${REPO_ROOT}/runs/${RUN_ID}/temp" "${REPO_ROOT}/runs/${BRAND}/${RUN_ID}/temp" 2>/dev/null || true
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Formal production + YouTube queue finished OK: ${RUN_ID}" | tee -a "${LOG_FILE}"
