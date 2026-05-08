#!/usr/bin/env python3
"""Snapshot Slurm GPU allocations every minute. Run from cron on head node."""
import csv
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("/fsx/gpumon/data/slurm.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)


def gpus_from_tres(tres_str: str) -> int:
    """Parse 'cpu=16,mem=128G,gres/gpu=4' style strings."""
    if not tres_str:
        return 0
    m = re.search(r"gres/gpu=(\d+)", tres_str)
    return int(m.group(1)) if m else 0


def gpus_from_gres_detail(job: dict) -> int:
    """Fallback: sum gres_detail across nodes."""
    total = 0
    for entry in job.get("gres_detail", []) or []:
        m = re.search(r"gpu(?::[^:]+)?:(\d+)", entry)
        if m:
            total += int(m.group(1))
    return total


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        raw = subprocess.check_output(
            ["squeue", "--json"], text=True, timeout=20
        )
    except subprocess.SubprocessError as e:
        print(f"squeue failed: {e}", file=sys.stderr)
        return 1

    data = json.loads(raw)
    new_file = not OUT.exists() or OUT.stat().st_size == 0

    with OUT.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow([
                "ts", "job_id", "user", "account", "partition",
                "state", "nodes", "node_list", "gpus"
            ])

        for job in data.get("jobs", []):
            state = job.get("job_state")
            # Slurm 24.11 sometimes returns state as list, sometimes str
            if isinstance(state, list):
                state = state[0] if state else ""
            if state != "RUNNING":
                continue

            tres_alloc = job.get("tres_alloc_str", "")
            gpus = gpus_from_tres(tres_alloc) or gpus_from_gres_detail(job)

            node_count = job.get("node_count", "")
            if isinstance(node_count, dict):
                node_count = node_count.get("number", "")

            w.writerow([
                ts,
                job.get("job_id", ""),
                job.get("user_name", ""),
                job.get("account", ""),
                job.get("partition", ""),
                state,
                node_count,
                job.get("nodes", ""),
                gpus,
            ])
    return 0


if __name__ == "__main__":
    sys.exit(main())
