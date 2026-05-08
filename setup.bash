#!/usr/bin/env bash
# Single-shot setup: installs on head node + fans out to all compute nodes.
# Run from the unzipped package directory on the HEAD node.
#
# Usage:
#   bash setup.bash                    # auto-detect partition
#   bash setup.bash --partition gpu    # explicit partition
#   bash setup.bash --partition dev --time 5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PARTITION=""
TIME=5

while [[ $# -gt 0 ]]; do
  case "$1" in
    --partition) PARTITION="$2"; shift 2 ;;
    --time)      TIME="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Step 1: install on head node
# ---------------------------------------------------------------------------
echo "════════════════════════════════════════════════════════════════════"
echo " HEAD NODE INSTALL"
echo "════════════════════════════════════════════════════════════════════"
bash "$SCRIPT_DIR/bin/install_head.sh"

# ---------------------------------------------------------------------------
# Step 2: pick a partition if not provided
# ---------------------------------------------------------------------------
if [[ -z "$PARTITION" ]]; then
  # Prefer the default partition (marked with * in sinfo), else first available
  PARTITION=$(sinfo -h -o "%P" 2>/dev/null \
              | sed 's/\*$//' \
              | head -1)
  if [[ -z "$PARTITION" ]]; then
    echo "ERROR: could not determine a Slurm partition. Re-run with --partition <name>." >&2
    exit 1
  fi
  echo
  echo "Using partition: $PARTITION (auto-detected; override with --partition)"
fi

# ---------------------------------------------------------------------------
# Step 3: count nodes in that partition
# ---------------------------------------------------------------------------
NNODES=$(sinfo -h -p "$PARTITION" -o "%D" 2>/dev/null | head -1 | tr -d ' ')
if [[ -z "${NNODES:-}" || "$NNODES" -lt 1 ]]; then
  echo "ERROR: no nodes found in partition '$PARTITION'." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 4: fan out install_node.sh to every node in the partition
# ---------------------------------------------------------------------------
echo
echo "════════════════════════════════════════════════════════════════════"
echo " COMPUTE NODE INSTALL ($NNODES nodes in partition '$PARTITION')"
echo "════════════════════════════════════════════════════════════════════"

# Use srun to run install_node.sh once on every node. --gres=gpu:0 means we
# don't reserve any GPUs, so this won't queue behind real workloads on busy
# clusters. --overlap lets us land alongside running jobs.
srun -N "$NNODES" \
     --ntasks-per-node=1 \
     --gres=gpu:0 \
     --time="$TIME" \
     --partition="$PARTITION" \
     --overlap \
     bash /fsx/gpumon/bin/install_node.sh

# ---------------------------------------------------------------------------
# Step 5: brief verification
# ---------------------------------------------------------------------------
echo
echo "════════════════════════════════════════════════════════════════════"
echo " VERIFICATION"
echo "════════════════════════════════════════════════════════════════════"
echo "Waiting 5s for the first DCGM samples to land ..."
sleep 5
ls -la /fsx/gpumon/data/ 2>/dev/null || true

echo
echo "Setup complete."
echo
echo "  • Slurm collector runs every minute via cron."
echo "  • DCGM collector runs as systemd on each compute node."
echo "  • View report any time with:  /fsx/gpumon/bin/report.py"
echo
echo "Give it ~2 minutes for the first data points, then run the report."
