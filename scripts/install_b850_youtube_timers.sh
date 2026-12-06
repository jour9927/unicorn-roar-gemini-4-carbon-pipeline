#!/usr/bin/env bash
# Install and enable brand-isolated B850M systemd --user timers for formal YouTube production.
# Strictly creates ONLY `hedgehog-audit-daily-prod.*` and `hedgehog-audit-yt-queue.*` units.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BRAND="${1:-hedgehog_audit}"
DAILY_TIME="${2:-10:00:00}"
UNIT_PREFIX="${BRAND//_/-}"
UNIT_DIR="${HOME}/.config/systemd/user"

mkdir -p "${UNIT_DIR}"

cat > "${UNIT_DIR}/${UNIT_PREFIX}-daily-prod.service" <<EOF
[Unit]
Description=Formal Daily Unattended Production & YouTube Publishing (${BRAND})
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
WorkingDirectory=${REPO_ROOT}
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/env bash ${REPO_ROOT}/scripts/youtube_production_job.sh ${BRAND}
TimeoutStartSec=7200
Nice=5
EOF

cat > "${UNIT_DIR}/${UNIT_PREFIX}-daily-prod.timer" <<EOF
[Unit]
Description=Run Daily Formal YouTube Production for ${BRAND} at ${DAILY_TIME}

[Timer]
OnCalendar=*-*-* ${DAILY_TIME}
RandomizedDelaySec=120
AccuracySec=1min
Persistent=true
Unit=${UNIT_PREFIX}-daily-prod.service

[Install]
WantedBy=timers.target
EOF

cat > "${UNIT_DIR}/${UNIT_PREFIX}-yt-queue.service" <<EOF
[Unit]
Description=Quota-Protected YouTube Upload Queue Drainer & Retry Worker (${BRAND})
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
WorkingDirectory=${REPO_ROOT}
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=PYTHONUNBUFFERED=1
ExecStart=${REPO_ROOT}/.venv/bin/python -u ${REPO_ROOT}/scripts/youtube_queue_worker.py drain --brand ${BRAND} --local
TimeoutStartSec=1800
Nice=10
EOF

cat > "${UNIT_DIR}/${UNIT_PREFIX}-yt-queue.timer" <<EOF
[Unit]
Description=Drain Quota-Protected YouTube Upload Queue for ${BRAND} every 30 minutes

[Timer]
OnBootSec=3min
OnUnitActiveSec=30min
AccuracySec=1min
Unit=${UNIT_PREFIX}-yt-queue.service

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now "${UNIT_PREFIX}-daily-prod.timer"
systemctl --user enable --now "${UNIT_PREFIX}-yt-queue.timer"

echo "=== Installed & Enabled Timers (${UNIT_PREFIX}) ==="
systemctl --user list-timers --all "${UNIT_PREFIX}-*" --no-pager
