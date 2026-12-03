#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ $# -eq 0 ]]; then
  exec ssh -F "${REPO_ROOT}/config/ssh_tailscale_mesh.conf" b850
fi
exec ssh -F "${REPO_ROOT}/config/ssh_tailscale_mesh.conf" b850 "export PATH=\"\$HOME/.local/bin:\$PATH\"; $*"
