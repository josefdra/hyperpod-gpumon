#!/usr/bin/env bash
# Run on each compute node (typically via srun from the head node).
# Installs gpumon-node.sh as a systemd service that tails dcgmi dmon.
set -euo pipefail

GPUMON_BIN=/fsx/gpumon/bin

echo "[$(hostname)] Installing per-node collector ..."

if [[ ! -f "$GPUMON_BIN/gpumon-node.sh" ]]; then
  echo "ERROR: $GPUMON_BIN/gpumon-node.sh not found. Run install_head.sh first."
  exit 1
fi

sudo cp "$GPUMON_BIN/gpumon-node.sh" /usr/local/bin/gpumon-node.sh
sudo chmod +x /usr/local/bin/gpumon-node.sh

sudo tee /etc/systemd/system/gpumon-node.service > /dev/null <<'EOF'
[Unit]
Description=GPU monitoring collector (DCGM -> /fsx CSV)
After=nvidia-dcgm.service remote-fs.target
Requires=nvidia-dcgm.service

[Service]
Type=simple
ExecStart=/usr/local/bin/gpumon-node.sh
Restart=always
RestartSec=10
User=root

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now gpumon-node.service
sudo systemctl status gpumon-node.service --no-pager | head -10

echo "[$(hostname)] Done."
