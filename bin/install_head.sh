#!/usr/bin/env bash
# One-shot installer for the head node.
# Run as the user that owns /fsx/gpumon (e.g., ubuntu). May prompt for sudo.
set -euo pipefail

GPUMON_ROOT=/fsx/gpumon
BIN_DIR="$GPUMON_ROOT/bin"
DATA_DIR="$GPUMON_ROOT/data"

SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/6] Creating directory tree under $GPUMON_ROOT ..."
# Use sudo for mkdir in case /fsx is root-owned, then chown back to current user
sudo mkdir -p "$BIN_DIR" "$DATA_DIR"
sudo chown -R "$(id -u):$(id -g)" "$GPUMON_ROOT"

echo "[2/6] Copying scripts to $BIN_DIR ..."
cp "$SRC_DIR/bin/gpumon-node.sh"    "$BIN_DIR/"
cp "$SRC_DIR/bin/collect_slurm.py"  "$BIN_DIR/"
cp "$SRC_DIR/bin/report.py"         "$BIN_DIR/"
cp "$SRC_DIR/bin/install_node.sh"   "$BIN_DIR/"
chmod +x "$BIN_DIR"/*.sh "$BIN_DIR"/*.py

echo "[3/6] Detecting cluster GPU count from sinfo ..."
DETECTED=$(
  sinfo -h -N -o "%N|%G" 2>/dev/null \
    | sort -u \
    | awk -F'|' '
        {
          line = $2
          n = 0
          while (match(line, /gpu(:[^:(]+)?:[0-9]+/)) {
            s = substr(line, RSTART, RLENGTH)
            sub(/.*:/, "", s)
            n += s
            line = substr(line, RSTART + RLENGTH)
          }
          total += n
        }
        END { print total+0 }
      '
) || DETECTED=0

if [[ "${DETECTED:-0}" -gt 0 ]]; then
  echo "  Detected $DETECTED GPUs across the cluster."
  # Update the fallback constant in report.py
  sed -i "s/^TOTAL_GPUS = .*/TOTAL_GPUS = detect_total_gpus() or $DETECTED/" "$BIN_DIR/report.py"
else
  echo "  Could not detect GPU count from sinfo — leaving fallback at 16."
fi

echo "[4/6] Ensuring pandas is available ..."
if ! python3 -c "import pandas" 2>/dev/null; then
  echo "  pandas not found — installing for current user"
  pip install --user pandas
fi

echo "[5/6] Adding cron entry for Slurm collector ..."
TMP_CRON=$(mktemp)
crontab -l 2>/dev/null > "$TMP_CRON" || true
if ! grep -q "collect_slurm.py" "$TMP_CRON"; then
  echo "* * * * * $BIN_DIR/collect_slurm.py >> $DATA_DIR/collect_slurm.log 2>&1" >> "$TMP_CRON"
  crontab "$TMP_CRON"
  echo "  cron entry added."
else
  echo "  cron entry already present, leaving as-is."
fi
rm "$TMP_CRON"

echo "[6/6] Done on head node."
echo
echo "Files in $BIN_DIR:"
ls -la "$BIN_DIR"
echo
echo "Next: deploy the per-node collector to compute nodes."
echo "From this head node, run (replace --partition / -N as appropriate):"
echo
echo "  srun -N\$(sinfo -h -p dev -o '%D' | head -1) --ntasks-per-node=1 \\"
echo "       --gres=gpu:0 --time=5 --partition=dev \\"
echo "       bash $BIN_DIR/install_node.sh"
