#!/usr/bin/env bash
# Bidirectional Git Sync & GitHub Push Bridge (runs on Alan Hub).
# Role separation:
#   - B850M (100.100.230.119) : Primary controller (all heavy/light compute, agy CLI, Telegram upload)
#   - Alan Hub (macOS)        : Git push gateway to GitHub `origin/main` + always-synced mirror ONLY
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
B850_REPO="/home/alan-eagle/unicorn-roar-gemini4carbon"
SSH_CFG="${REPO_ROOT}/config/ssh_tailscale_mesh.conf"
export GIT_SSH_COMMAND="ssh -F ${SSH_CFG} -o BatchMode=yes -o ConnectTimeout=8"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

MODE="auto"
SYNC_ASSETS=0
for arg in "$@"; do
  case "${arg}" in
    --auto) MODE="auto" ;;
    --push) MODE="push" ;;
    --assets) SYNC_ASSETS=1 ;;
  esac
done

cd "${REPO_ROOT}"

# Atomic lockfile to prevent overlapping sync runs (explicit --push waits for active --auto lock)
LOCK_DIR="${REPO_ROOT}/.sync.lock"
WAIT_SECS=0
while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
  if [[ -f "${LOCK_DIR}/pid" ]]; then
    OLD_PID="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
    if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
      if [[ "${MODE}" == "auto" ]]; then
        exit 0
      fi
      if [[ "${WAIT_SECS}" -ge 30 ]]; then
        echo "[hub-sync] Timed out waiting for active sync (pid=${OLD_PID})" >&2
        exit 1
      fi
      sleep 1
      WAIT_SECS=$((WAIT_SECS + 1))
      continue
    fi
  fi
  rm -rf "${LOCK_DIR}"
done
echo "$$" > "${LOCK_DIR}/pid"
trap 'rm -rf "${LOCK_DIR}"' EXIT

log() {
  printf '[%s] [hub-sync] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

# Ensure git remote `b850` exists
if ! git remote get-url b850 >/dev/null 2>&1; then
  git remote add b850 "ssh://b850${B850_REPO}"
else
  git remote set-url b850 "ssh://b850${B850_REPO}"
fi

# Quick reachability probe for B850M
if ! ssh -F "${SSH_CFG}" -o BatchMode=yes -o ConnectTimeout=5 b850 "test -d '${B850_REPO}/.git'" 2>/dev/null; then
  if [[ "${MODE}" == "auto" ]]; then
    exit 0
  fi
  log "ERROR: B850M unreachable over Tailscale SSH."
  exit 1
fi

git fetch --quiet b850 main || true
git fetch --quiet origin main || true

LOCAL_HEAD="$(git rev-parse HEAD)"
B850_HEAD="$(git rev-parse b850/main 2>/dev/null || echo "${LOCAL_HEAD}")"
ORIGIN_HEAD="$(git rev-parse origin/main 2>/dev/null || echo "${LOCAL_HEAD}")"

hub_tracked_clean() {
  git diff --quiet && git diff --cached --quiet
}

# 1. If B850M has newer commits (B850M is primary controller), pull them into Alan Hub first
if [[ "${B850_HEAD}" != "${LOCAL_HEAD}" ]]; then
  if git merge-base --is-ancestor "${LOCAL_HEAD}" "${B850_HEAD}"; then
    if hub_tracked_clean; then
      log "Pulling newer commits from B850M (${LOCAL_HEAD:0:7} -> ${B850_HEAD:0:7})..."
      git merge --ff-only b850/main
      LOCAL_HEAD="$(git rev-parse HEAD)"
    else
      log "SKIP pull from B850M: Alan Hub has uncommitted tracked changes."
    fi
  fi
fi

# 2. If origin/main is ahead of local HEAD (e.g. external commit), fast-forward Alan Hub
if [[ "${ORIGIN_HEAD}" != "${LOCAL_HEAD}" ]]; then
  if git merge-base --is-ancestor "${LOCAL_HEAD}" "${ORIGIN_HEAD}"; then
    if hub_tracked_clean; then
      log "Fast-forwarding Alan Hub to origin/main (${LOCAL_HEAD:0:7} -> ${ORIGIN_HEAD:0:7})..."
      git merge --ff-only origin/main
      LOCAL_HEAD="$(git rev-parse HEAD)"
    fi
  fi
fi

# 3. Alan Hub's primary duty: push any commits ahead of origin/main to GitHub!
if [[ "${LOCAL_HEAD}" != "${ORIGIN_HEAD}" ]]; then
  if git merge-base --is-ancestor "${ORIGIN_HEAD}" "${LOCAL_HEAD}"; then
    log "Pushing Alan Hub HEAD (${LOCAL_HEAD:0:7}) -> GitHub origin/main..."
    git push origin main
    ORIGIN_HEAD="$(git rev-parse origin/main)"
  else
    log "WARN: Local HEAD (${LOCAL_HEAD:0:7}) diverged from origin/main (${ORIGIN_HEAD:0:7}); manual reconcile needed."
  fi
fi

# 4. If Alan Hub / origin/main is ahead of B850M, fast-forward B850M safely (never clobber dirty tree)
if [[ "${LOCAL_HEAD}" != "${B850_HEAD}" ]]; then
  if git merge-base --is-ancestor "${B850_HEAD}" "${LOCAL_HEAD}"; then
    log "Fast-forwarding B850M (${B850_HEAD:0:7} -> ${LOCAL_HEAD:0:7})..."
    ssh -F "${SSH_CFG}" -o BatchMode=yes b850 "cd '${B850_REPO}' && \
      if git diff --quiet && git diff --cached --quiet; then \
        (git fetch --quiet origin main && git merge --ff-only origin/main) || \
        (git fetch --quiet alan-hub main && git merge --ff-only alan-hub/main); \
      else \
        echo '[b850] SKIP fast-forward: uncommitted tracked changes on B850M'; \
      fi"
  fi
fi

# 5. Optional runtime asset sync (only when explicitly requested via --assets)
if [[ "${SYNC_ASSETS}" -eq 1 ]]; then
  log "Syncing gitignored runtime assets to B850M..."
  RSYNC_SSH="ssh -F ${SSH_CFG} -o BatchMode=yes"
  if [[ -d "${REPO_ROOT}/assets/meme_pack" ]]; then
    rsync -az -e "${RSYNC_SSH}" "${REPO_ROOT}/assets/meme_pack/" "b850:${B850_REPO}/assets/meme_pack/"
  fi
  if [[ -d "${REPO_ROOT}/assets/broll_video_cache" ]]; then
    rsync -az -e "${RSYNC_SSH}" "${REPO_ROOT}/assets/broll_video_cache/" "b850:${B850_REPO}/assets/broll_video_cache/"
  fi
  if [[ -f "${REPO_ROOT}/config/runtime_endpoints.json" ]]; then
    rsync -az -e "${RSYNC_SSH}" "${REPO_ROOT}/config/runtime_endpoints.json" "b850:${B850_REPO}/config/runtime_endpoints.json"
    ssh -F "${SSH_CFG}" -o BatchMode=yes b850 "chmod 600 '${B850_REPO}/config/runtime_endpoints.json'"
  fi
fi
