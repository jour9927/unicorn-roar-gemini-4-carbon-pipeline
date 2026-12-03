#!/usr/bin/env bash
# Invoke on B850M primary controller to commit changes (optional) and trigger Alan Hub to sync + `git push origin main`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HUB_REPO="/Users/alan_dingchaoliao/Downloads/獨角獸那麼叫"
HOST_LC="$(hostname | tr '[:upper:]' '[:lower:]')"

cd "${REPO_ROOT}"

COMMIT_MSG="${1:-}"
if [[ -n "${COMMIT_MSG}" ]]; then
  git add -A
  if ! git diff --cached --quiet; then
    git commit -m "${COMMIT_MSG}"
  fi
fi

if [[ "${HOST_LC}" == *b850* || "${HOST_LC}" == *alan-eagle* ]]; then
  echo "[B850M -> Alan Hub] Triggering Alan Hub mirror sync + GitHub git push..."
  exec ssh -o BatchMode=yes -o ConnectTimeout=10 alan-hub \
    "cd '${HUB_REPO}' && ./scripts/sync_b850_hub.sh --push"
else
  exec "${SCRIPT_DIR}/sync_b850_hub.sh" --push
fi
