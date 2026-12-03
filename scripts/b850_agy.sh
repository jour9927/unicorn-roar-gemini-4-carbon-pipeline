#!/usr/bin/env bash
# Run Antigravity CLI (`agy`) on the B850M primary controller (zero re-auth, full project env).
# Works both when called locally on B850M and remotely from Alan Hub over Tailscale SSH.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOST_LC="$(hostname | tr '[:upper:]' '[:lower:]')"
B850_REPO="/home/alan-eagle/unicorn-roar-gemini4carbon"

if [[ "${HOST_LC}" == *b850* || "${HOST_LC}" == *alan-eagle* ]]; then
  export PATH="$HOME/.local/bin:$PATH"
  if [[ -f "$HOME/.config/unicorn-roar/env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$HOME/.config/unicorn-roar/env"
    set +a
  fi
  cd "${REPO_ROOT}"
  exec "${HOME}/.local/bin/agy" "$@"
fi

FWD_ARGS=""
for arg in "$@"; do
  FWD_ARGS+=" $(printf '%q' "${arg}")"
done

SSH_TTY_FLAG=(-q)
IS_HEADLESS=0
for arg in "$@"; do
  case "${arg}" in
    -p|--print|--prompt|--output-format) IS_HEADLESS=1 ;;
  esac
done
if [[ "${IS_HEADLESS}" -eq 0 && -t 0 && -t 1 ]]; then
  SSH_TTY_FLAG=(-q -t)
fi

exec ssh -F "${REPO_ROOT}/config/ssh_tailscale_mesh.conf" "${SSH_TTY_FLAG[@]}" b850 \
  "export PATH=\"\$HOME/.local/bin:\$PATH\"; [ -f \"\$HOME/.config/unicorn-roar/env\" ] && set -a && . \"\$HOME/.config/unicorn-roar/env\" && set +a || true; cd '${B850_REPO}' && exec \"\$HOME/.local/bin/agy\"${FWD_ARGS}"
