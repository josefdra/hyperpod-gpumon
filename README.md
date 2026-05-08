# HyperPod GPU Monitoring

A small, dependency-light monitoring system for an AWS HyperPod Slurm cluster.
Tracks real GPU utilization (DCGM) and Slurm allocations, emits a terminal
report classifying GPU-time as **WORKING**, **LOADED** (model in VRAM but
no compute), or **IDLE**.

No AWS resources are created. No external services. CSVs on shared FSx,
systemd on compute nodes, cron on head node, one report script you run
when you want to see results.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  HEAD / CONTROLLER NODE                                          │
│                                                                  │
│   cron every 60s ──► collect_slurm.py ──► /fsx/gpumon/data/      │
│                                              slurm.csv           │
│                                                                  │
│   on demand     ──► report.py        ──► terminal output         │
└──────────────────────────────────────────────────────────────────┘
                              ▲ reads
                              │
┌──────────────────────────────────────────────────────────────────┐
│  COMPUTE NODES (each)                                            │
│                                                                  │
│   systemd ──► gpumon-node.sh ──► dcgmi dmon ──► /fsx/gpumon/data/│
│                                                  dcgm_<host>.csv │
└──────────────────────────────────────────────────────────────────┘
```

## Prerequisites

- Slurm cluster (tested on Slurm 24.11) with `squeue --json` working
- DCGM running on compute nodes (`systemctl status nvidia-dcgm`)
- A shared filesystem mounted at `/fsx` on head node and all compute nodes
- `python3` and `pandas` available on the head node
- Sudo access on compute nodes (one-shot, for installing the systemd unit)

If your shared FS is not at `/fsx`, edit the path constants at the top of:
- `bin/gpumon-node.sh`
- `bin/collect_slurm.py`
- `bin/report.py`
- `bin/install_head.sh`

## Setup

### Quickstart — one command

From the head node, in the unzipped package directory:

```bash
bash setup.bash
```

This will:
1. Install scripts to `/fsx/gpumon/bin/` and create `/fsx/gpumon/data/`
2. Auto-detect total cluster GPU count from `sinfo` and bake it into `report.py`
3. Add the cron entry for the Slurm collector
4. Pick the default Slurm partition automatically
5. `srun` to every node in that partition and install the per-node systemd service

If you want to target a specific partition:

```bash
bash setup.bash --partition gpu
bash setup.bash --partition dev --time 5
```

After ~2 minutes, run:

```bash
/fsx/gpumon/bin/report.py
```

### Manual setup (if `setup.bash` doesn't fit your workflow)

#### Step 1 — get the files onto the head node

Unzip this package somewhere on the head node, e.g.:

```bash
unzip hyperpod-gpumon.zip -d ~/hyperpod-gpumon
cd ~/hyperpod-gpumon
```

#### Step 2 — install on the head node

```bash
bash bin/install_head.sh
```

This will:
- create `/fsx/gpumon/{bin,data}`
- copy all scripts into `/fsx/gpumon/bin/`
- detect total GPU count from `sinfo` and patch `report.py`
- install `pandas` if missing
- add a cron entry running `collect_slurm.py` every minute

Verify:

```bash
crontab -l | grep collect_slurm
ls /fsx/gpumon/bin/
grep ^TOTAL_GPUS /fsx/gpumon/bin/report.py
```

#### Step 3 — install on each compute node

The compute nodes need `gpumon-node.sh` running as a systemd service.

**Option A — fan out via srun**

```bash
srun -N$(sinfo -h -p dev -o '%D' | head -1) --ntasks-per-node=1 \
     --gres=gpu:0 --time=5 --partition=dev --overlap \
     bash /fsx/gpumon/bin/install_node.sh
```

This requires passwordless sudo on the compute nodes (default on most
HyperPod AMIs). If sudo prompts, fall back to Option B.

**Option B — SSH to each compute node manually**

```bash
ssh ip-10-19-1-162 'bash /fsx/gpumon/bin/install_node.sh'
ssh ip-10-19-1-230 'bash /fsx/gpumon/bin/install_node.sh'
```

Verify the service is running on each node:

```bash
srun -w ip-10-19-1-162 --gres=gpu:0 --time=1 \
     systemctl status gpumon-node.service --no-pager
```

### Verify cluster size was auto-detected

The installer auto-detects total GPU count from `sinfo` and bakes it into
`report.py`. Verify:

```bash
grep ^TOTAL_GPUS /fsx/gpumon/bin/report.py
# Should show e.g.: TOTAL_GPUS = detect_total_gpus() or 40
```

The number after `or` is the install-time fallback. At each report run,
the script tries `sinfo` first and only falls back if that fails. So if
nodes get added or removed later, the report adapts automatically with
no edits.

## Usage

After ~2 minutes of collection, run:

```bash
/fsx/gpumon/bin/report.py
```

The report covers the **entire collection window** since the services
started. There are no flags — just run it whenever you want a snapshot.

To save a snapshot:

```bash
/fsx/gpumon/bin/report.py > ~/gpumon-$(date +%F-%H%M).txt
```

To view a long report comfortably:

```bash
/fsx/gpumon/bin/report.py | less -R
```

## What the report shows

1. **Overview** — collection window, sample counts (sanity check)
2. **GPU Utilization Summary** — the headline. Three states with bars:
   - **WORKING** — SM ≥ 5%, real compute happening
   - **LOADED** — model in VRAM (≥ 4 GiB) but SM < 5%, e.g. an inference
     server idling between requests
   - **IDLE** — neither
   - Plus mean SM% / mean memory / mean power *when actually working*
3. **Per-node** — same three states broken out by node
4. **Per-gpu** — per-GPU activity bar; quickly spot lopsided usage
5. **Timeline** — hourly buckets showing when work actually happened
6. **Longest workloads** — top continuous WORKING stretches per GPU
7. **Slurm view** — what the scheduler sees, plus a "tracked vs untracked"
   line that flags compute happening outside Slurm

## Tuning thresholds

In `bin/report.py`:

```python
SM_WORKING = 5.0          # % SM utilization to count as WORKING
MEM_LOADED_GIB = 4.0      # GiB of VRAM to count as LOADED
```

Defaults are sensible for inference + training. Lower `SM_WORKING` to 2 if
you want to catch lightweight workloads.

## Files and where they go

| Source                       | Goes to                                    | Used by                  |
|------------------------------|--------------------------------------------|--------------------------|
| `bin/gpumon-node.sh`         | `/fsx/gpumon/bin/` and `/usr/local/bin/`   | systemd on compute nodes |
| `bin/collect_slurm.py`       | `/fsx/gpumon/bin/`                         | cron on head node        |
| `bin/report.py`              | `/fsx/gpumon/bin/`                         | run on demand            |
| `bin/install_head.sh`        | run from the unzipped tree, head node      | one-time setup           |
| `bin/install_node.sh`        | `/fsx/gpumon/bin/` (after head install)    | one-time setup per node  |
| `systemd/gpumon-node.service`| `/etc/systemd/system/` on compute nodes    | (installed by install_node.sh) |

## Data files

| File                                     | Created by                  | Format |
|------------------------------------------|-----------------------------|--------|
| `/fsx/gpumon/data/dcgm_<hostname>.csv`   | `gpumon-node.sh` per node   | one row per GPU per minute |
| `/fsx/gpumon/data/slurm.csv`             | `collect_slurm.py` on head  | one row per running job per minute |
| `/fsx/gpumon/data/collect_slurm.log`     | cron stderr/stdout          | log |

These files grow ~slowly. For a 2-node, 16-GPU cluster:
- `dcgm_*.csv`: ~15 KB/hour combined
- `slurm.csv`: ~1 KB/minute when busy

A 5-day window produces roughly 5 MB of data total. No rotation needed.

## Uninstall

On each compute node:

```bash
sudo systemctl disable --now gpumon-node.service
sudo rm /etc/systemd/system/gpumon-node.service /usr/local/bin/gpumon-node.sh
sudo systemctl daemon-reload
```

On head node:

```bash
crontab -l | grep -v collect_slurm.py | crontab -
```

The CSVs in `/fsx/gpumon/data/` remain — keep them as a record or delete:

```bash
rm -rf /fsx/gpumon
```

## Troubleshooting

**Report says "0 Slurm snapshots" but DCGM has data.** Either no Slurm
jobs are running, or partners are running workloads outside Slurm
(direct SSH to compute nodes). The report's "Slurm scheduler view"
section will tell you which.

**`squeue --json` errors on Slurm < 20.11.** Update Slurm or rewrite
`collect_slurm.py` to parse text output. The schema also drifts between
Slurm versions; if `gpus` is always 0, dump one record with
`squeue --json | jq '.jobs[0]'` and adjust the parser.

**`dcgmi dmon` shows N/A for tensor/dram active.** This is a profiling
permissions thing — the GPUTL and FBUSD columns (the ones the report
actually uses) still work fine. Safe to ignore.

**Per-node CSVs not appearing under `/fsx/gpumon/data/`.** Check:
```bash
srun -w <node> --gres=gpu:0 --time=1 \
     journalctl -u gpumon-node.service --no-pager -n 50
```
Most common cause: `/fsx` not mounted on that node, or `nvidia-dcgm`
service not running.
