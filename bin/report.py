#!/usr/bin/env python3
"""GPU monitoring report — focus on actual compute utilization."""
import glob
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA = Path("/fsx/gpumon/data")


def detect_total_gpus():
    """Sum GRES across all nodes Slurm knows about. Returns int or None."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["sinfo", "-h", "-N", "-o", "%N|%G"],
            text=True, timeout=10,
        )
    except Exception:
        return None
    seen = {}  # dedupe — sinfo lists each node once per partition
    for line in out.strip().splitlines():
        if "|" not in line:
            continue
        node, gres = line.split("|", 1)
        total = 0
        for m in re.finditer(r"gpu(?::[^:(]+)?:(\d+)", gres):
            total += int(m.group(1))
        seen[node] = total
    s = sum(seen.values())
    return s if s > 0 else None


TOTAL_GPUS = detect_total_gpus() or 16  # fallback if sinfo unavailable

# State thresholds (per GPU sample)
SM_WORKING = 5.0          # % — above this we consider it computing
MEM_LOADED_GIB = 4.0      # GiB — above this we consider a model loaded


# ---------------------------------------------------------------------------
def load_dcgm() -> pd.DataFrame:
    files = glob.glob(str(DATA / "dcgm_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    for col in ("gputl", "fbusd_mb", "power_w"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["bucket"] = df["ts"].dt.floor("1min")
    df["mem_gib"] = df["fbusd_mb"] / 1024
    df["state"] = classify(df)
    return df


def classify(df: pd.DataFrame) -> pd.Series:
    """Classify each GPU sample as IDLE / LOADED / WORKING."""
    sm = df["gputl"].fillna(0)
    mem = df["mem_gib"].fillna(0)
    state = pd.Series("IDLE", index=df.index)
    state[mem >= MEM_LOADED_GIB] = "LOADED"
    state[sm >= SM_WORKING] = "WORKING"
    return state


def load_slurm() -> pd.DataFrame:
    f = DATA / "slurm.csv"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_csv(f)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["gpus"] = pd.to_numeric(df["gpus"], errors="coerce").fillna(0).astype(int)
    df["bucket"] = df["ts"].dt.floor("1min")
    return df


# ---------------------------------------------------------------------------
def hr(char="─", width=78):
    print(char * width)


def header(title):
    print()
    print(f"  {title}")
    hr()


def bigheader(title):
    print()
    hr("═")
    print(f" {title}")
    hr("═")


def bar(value, vmax, width=30):
    if vmax <= 0:
        return " " * width
    n = int(round(width * min(value, vmax) / vmax))
    return "█" * n + "░" * (width - n)


def fmt_dur(seconds):
    if seconds is None or pd.isna(seconds):
        return "—"
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, _ = divmod(s, 60)
    if d:
        return f"{d}d{h:02d}h"
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m"


def expand_hostlist(s):
    m = re.match(r"^(.*?)\[([\d,\-]+)\](.*)$", s)
    if not m:
        return [s]
    prefix, body, suffix = m.groups()
    out = []
    for part in body.split(","):
        if "-" in part:
            a, b = part.split("-")
            for i in range(int(a), int(b) + 1):
                out.append(f"{prefix}{i}{suffix}")
        else:
            out.append(f"{prefix}{part}{suffix}")
    return out


# ===========================================================================
# REPORT
# ===========================================================================
def report_overview(slurm, dcgm):
    bigheader("OVERVIEW")
    if dcgm.empty:
        print("  No DCGM data collected yet.")
        return

    start = dcgm["ts"].min()
    end = dcgm["ts"].max()
    duration = (end - start).total_seconds()

    print(f"  Window:        {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC "
          f"({fmt_dur(duration)})")
    print(f"  Cluster:       {TOTAL_GPUS} GPUs")
    print(f"  DCGM samples:  {len(dcgm):,}")
    if not slurm.empty:
        running = (slurm["gpus"] > 0).sum()
        print(f"  Slurm jobs observed: {slurm['job_id'].nunique()} unique "
              f"({running:,} running snapshots)")
    else:
        print("  Slurm jobs observed: 0")


def report_headline(dcgm):
    """The number you actually care about: real compute utilization."""
    bigheader("GPU UTILIZATION SUMMARY")
    if dcgm.empty:
        print("  No data.")
        return

    counts = dcgm["state"].value_counts()
    n_total = len(dcgm)
    n_working = counts.get("WORKING", 0)
    n_loaded = counts.get("LOADED", 0)
    n_idle = counts.get("IDLE", 0)

    # Each sample is ~1 GPU-minute (60s collection cadence)
    gpu_hours = lambda n: n / 60

    print(f"  Time accounting (in GPU-hours, summed across all GPUs):")
    print()
    print(f"    WORKING   {gpu_hours(n_working):>8.1f}  "
          f"|{bar(n_working, n_total)}| {n_working/n_total*100:>5.1f}%   "
          f"(SM ≥ {SM_WORKING:.0f}%)")
    print(f"    LOADED    {gpu_hours(n_loaded):>8.1f}  "
          f"|{bar(n_loaded, n_total)}| {n_loaded/n_total*100:>5.1f}%   "
          f"(model in VRAM, no compute)")
    print(f"    IDLE      {gpu_hours(n_idle):>8.1f}  "
          f"|{bar(n_idle, n_total)}| {n_idle/n_total*100:>5.1f}%   "
          f"(empty)")
    hr()
    print(f"    TOTAL     {gpu_hours(n_total):>8.1f} GPU-hours")
    print()

    # The headline metric
    working = dcgm[dcgm["state"] == "WORKING"]
    if not working.empty:
        mean_sm_when_working = working["gputl"].mean()
        print(f"  ► When actually working, mean SM utilization: "
              f"{mean_sm_when_working:.1f}%")
        print(f"  ► When actually working, mean memory used: "
              f"{working['mem_gib'].mean():.1f} GiB")
        print(f"  ► When actually working, mean power: "
              f"{working['power_w'].mean():.0f} W per GPU")

    # Efficiency framings
    if n_loaded + n_working > 0:
        active_efficiency = n_working / (n_working + n_loaded) * 100
        print()
        print(f"  ► Of time GPUs were occupied (loaded or working), "
              f"{active_efficiency:.1f}% was real compute.")


def report_per_node(dcgm):
    bigheader("PER-NODE BREAKDOWN")
    if dcgm.empty:
        print("  No data.")
        return

    rows = []
    for node, sub in dcgm.groupby("node"):
        n = len(sub)
        n_w = (sub["state"] == "WORKING").sum()
        n_l = (sub["state"] == "LOADED").sum()
        n_i = (sub["state"] == "IDLE").sum()
        working = sub[sub["state"] == "WORKING"]
        rows.append({
            "node": node,
            "working_pct": n_w / n * 100,
            "loaded_pct": n_l / n * 100,
            "idle_pct": n_i / n * 100,
            "sm_when_working": working["gputl"].mean() if not working.empty else float("nan"),
            "mean_mem": sub["mem_gib"].mean(),
            "peak_mem": sub["mem_gib"].max(),
            "mean_pwr": sub["power_w"].mean(),
        })
    df = pd.DataFrame(rows).sort_values("node")

    print(f"  {'NODE':<22} {'WORKING':>9} {'LOADED':>9} {'IDLE':>7} "
          f"{'SM% (work)':>11} {'MEAN MEM':>10} {'PEAK MEM':>10}")
    hr()
    for _, r in df.iterrows():
        sm = f"{r['sm_when_working']:>10.1f}%" if pd.notna(r['sm_when_working']) else f"{'—':>11}"
        print(f"  {r['node'][:22]:<22} "
              f"{r['working_pct']:>8.1f}% "
              f"{r['loaded_pct']:>8.1f}% "
              f"{r['idle_pct']:>6.1f}% "
              f"{sm} "
              f"{r['mean_mem']:>8.1f}G "
              f"{r['peak_mem']:>8.1f}G")


def report_per_gpu(dcgm):
    bigheader("PER-GPU BREAKDOWN")
    if dcgm.empty:
        print("  No data.")
        return

    rows = []
    for (node, gpu), sub in dcgm.groupby(["node", "gpu"]):
        n = len(sub)
        n_w = (sub["state"] == "WORKING").sum()
        working = sub[sub["state"] == "WORKING"]
        rows.append({
            "lane": f"{node[-3:]}/g{gpu}",
            "working_pct": n_w / n * 100,
            "sm_when_working": working["gputl"].mean() if not working.empty else float("nan"),
            "mean_mem": sub["mem_gib"].mean(),
        })
    df = pd.DataFrame(rows).sort_values(["lane"])

    print(f"  {'GPU':<10} {'WORKING':>9} {'SM% (work)':>11} {'MEAN MEM':>10}  ACTIVITY")
    hr()
    for _, r in df.iterrows():
        sm = f"{r['sm_when_working']:>10.1f}%" if pd.notna(r['sm_when_working']) else f"{'—':>11}"
        print(f"  {r['lane']:<10} "
              f"{r['working_pct']:>8.1f}% "
              f"{sm} "
              f"{r['mean_mem']:>8.1f}G  "
              f"|{bar(r['working_pct'], 100, width=20)}|")


def report_timeline(dcgm):
    """Hourly buckets showing when work actually happened."""
    bigheader("TIMELINE — hourly working % across cluster")
    if dcgm.empty:
        print("  No data.")
        return

    dcgm = dcgm.copy()
    dcgm["hour"] = dcgm["ts"].dt.floor("1h")
    g = dcgm.groupby("hour").apply(
        lambda x: pd.Series({
            "working_pct": (x["state"] == "WORKING").mean() * 100,
            "loaded_pct": (x["state"] == "LOADED").mean() * 100,
            "sm_when_working": x.loc[x["state"] == "WORKING", "gputl"].mean(),
        }),
        include_groups=False,
    )
    print(f"  {'HOUR (UTC)':<18} {'WORKING':>8} {'LOADED':>8} "
          f"{'SM% (work)':>11}  ACTIVITY")
    hr()
    for hour, r in g.iterrows():
        sm = f"{r['sm_when_working']:>10.1f}%" if pd.notna(r['sm_when_working']) else f"{'—':>11}"
        print(f"  {hour:%Y-%m-%d %H:%M}   "
              f"{r['working_pct']:>6.1f}% "
              f"{r['loaded_pct']:>6.1f}% "
              f"{sm}  "
              f"|{bar(r['working_pct'], 100, width=20)}|")


def report_slurm(slurm, dcgm):
    """Brief Slurm context — only if there's anything to show."""
    bigheader("SLURM SCHEDULER VIEW")
    if slurm.empty or (slurm["gpus"] > 0).sum() == 0:
        print("  No Slurm jobs ran in this window.")
        if not dcgm.empty and (dcgm["state"] == "WORKING").any():
            n_working = (dcgm["state"] == "WORKING").sum()
            print(f"  But DCGM observed {n_working/60:.1f} GPU-hours of real work.")
            print(f"  → All compute happened outside the scheduler.")
        return

    per_ts = slurm.groupby("ts")["gpus"].sum()
    print(f"  Mean reserved:  {per_ts.mean():.1f} / {TOTAL_GPUS} GPUs")
    print(f"  Peak reserved:  {per_ts.max():.0f} / {TOTAL_GPUS} GPUs")
    print(f"  GPU-hours reserved: {per_ts.sum() / 60:.1f}")

    print()
    print(f"  {'USER':<16} {'JOBS':>5} {'GPU-HOURS':>11} {'AVG GPUs':>10}")
    hr()
    for user, sub in slurm.groupby("user"):
        gpu_h = sub["gpus"].sum() / 60
        jobs = sub["job_id"].nunique()
        avg = sub.loc[sub["gpus"] > 0, "gpus"].mean()
        print(f"  {str(user)[:16]:<16} {jobs:>5} {gpu_h:>11.1f} {avg:>10.1f}")

    if not dcgm.empty:
        active = dcgm[dcgm["state"] == "WORKING"]
        if not active.empty:
            alloc_keys = set()
            for _, r in slurm.iterrows():
                if r["gpus"] <= 0 or pd.isna(r["node_list"]):
                    continue
                for node in expand_hostlist(str(r["node_list"])):
                    alloc_keys.add((r["bucket"], node))
            tracked = active.apply(
                lambda x: (x["bucket"], x["node"]) in alloc_keys, axis=1
            )
            n_tracked = tracked.sum()
            n_total = len(active)
            n_untracked = n_total - n_tracked
            print()
            print(f"  Of {n_total/60:.1f} working GPU-hours:")
            print(f"    via Slurm:     {n_tracked/60:>6.1f}h ({n_tracked/n_total*100:.1f}%)")
            print(f"    outside Slurm: {n_untracked/60:>6.1f}h ({n_untracked/n_total*100:.1f}%)")


def report_top_workloads(dcgm):
    """Continuous working stretches per GPU."""
    bigheader("LONGEST CONTINUOUS WORKLOADS")
    if dcgm.empty:
        print("  No data.")
        return

    runs = []
    for (node, gpu), sub in dcgm.sort_values("ts").groupby(["node", "gpu"]):
        sub = sub.reset_index(drop=True)
        in_run = False
        run_start = None
        run_sm = []
        run_mem = []
        for _, r in sub.iterrows():
            if r["state"] == "WORKING":
                if not in_run:
                    in_run = True
                    run_start = r["ts"]
                    run_sm = []
                    run_mem = []
                run_sm.append(r["gputl"])
                run_mem.append(r["mem_gib"])
            else:
                if in_run:
                    runs.append({
                        "node": node, "gpu": gpu,
                        "start": run_start, "end": r["ts"],
                        "duration": (r["ts"] - run_start).total_seconds(),
                        "mean_sm": sum(run_sm) / len(run_sm),
                        "mean_mem": sum(run_mem) / len(run_mem),
                    })
                    in_run = False
        if in_run:
            runs.append({
                "node": node, "gpu": gpu,
                "start": run_start, "end": sub["ts"].iloc[-1],
                "duration": (sub["ts"].iloc[-1] - run_start).total_seconds(),
                "mean_sm": sum(run_sm) / len(run_sm),
                "mean_mem": sum(run_mem) / len(run_mem),
            })

    if not runs:
        print("  No working stretches found.")
        return

    df = pd.DataFrame(runs).sort_values("duration", ascending=False).head(10)
    print(f"  {'GPU':<22} {'START (UTC)':<17} {'DURATION':>10} "
          f"{'MEAN SM%':>10} {'MEAN MEM':>10}")
    hr()
    for _, r in df.iterrows():
        lane = f"{r['node']}/g{r['gpu']}"
        print(f"  {lane[:22]:<22} {r['start']:%Y-%m-%d %H:%M} "
              f"{fmt_dur(r['duration']):>10} "
              f"{r['mean_sm']:>9.1f}% {r['mean_mem']:>8.1f}G")


# ===========================================================================
def main():
    slurm = load_slurm()
    dcgm = load_dcgm()

    print()
    hr("█")
    print("  HYPERPOD GPU MONITORING REPORT")
    print(f"  Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    print(f"  Definitions: WORKING = SM ≥ {SM_WORKING:.0f}%   "
          f"LOADED = mem ≥ {MEM_LOADED_GIB:.0f} GiB without compute   "
          f"IDLE = neither")
    hr("█")

    report_overview(slurm, dcgm)
    report_headline(dcgm)
    report_per_node(dcgm)
    report_per_gpu(dcgm)
    report_timeline(dcgm)
    report_top_workloads(dcgm)
    report_slurm(slurm, dcgm)
    print()


if __name__ == "__main__":
    main()
