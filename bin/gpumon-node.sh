#!/usr/bin/env bash
# Runs on each compute node as a systemd service.
# Tails dcgmi dmon at 60s cadence and appends one CSV row per GPU per tick
# to a per-node CSV file on the shared filesystem.
set -euo pipefail

OUTDIR=/fsx/gpumon/data
mkdir -p "$OUTDIR"
HOST=$(hostname -s)
OUT="$OUTDIR/dcgm_${HOST}.csv"

# Header (only if file is new)
if [[ ! -s "$OUT" ]]; then
  echo "ts,node,gpu,gputl,fbusd_mb,tensor_active,dram_active,power_w" > "$OUT"
fi

# DCGM field IDs:
#   203 = GPUTL (SM utilization %)
#   252 = FBUSD (framebuffer used, MiB)
#  1004 = TENSO (tensor pipe active fraction; may be N/A without profiling perms)
#  1005 = DRAMA (memory bandwidth active fraction; may be N/A without profiling perms)
#   155 = POWER (W)
# -d 60000 = 60s sample interval, runs until killed
unset CUDA_VISIBLE_DEVICES

dcgmi dmon -e 203,252,1004,1005,155 -d 60000 \
  | awk -v host="$HOST" -v out="$OUT" '
    /^GPU/ {
      ts = strftime("%Y-%m-%dT%H:%M:%SZ", systime(), 1)
      # $1=GPU, $2=idx, $3=GPUTL, $4=FBUSD, $5=TENSO, $6=DRAMA, $7=POWER
      printf("%s,%s,%s,%s,%s,%s,%s,%s\n", ts, host, $2, $3, $4, $5, $6, $7) >> out
      fflush(out)
    }'
