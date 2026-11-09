"""Describe the workload before simulating it.

Answers the professor's Update I questions ("what is the job arrival rate?",
"did you make a distribution?") and gives the numbers needed to pick the
load levels for RQ1:
  - how fast jobs arrive, and how bursty the arrivals are
  - how many GPUs jobs ask for, and how long they run
  - how much GPU work there is compared with each cluster option's size

Uses the same arrival and runtime definitions as the simulator
(sim.simulator.load_jobs_csv), so the numbers match what the simulator replays.

Run from the repository root:
    python3 -m scripts.workload data/jobs.csv data/machines_log.csv data/machines_list.csv data/machines_max.csv
"""

import argparse
import csv
import os
from datetime import datetime, timedelta

import numpy as np

from sim.machines import load_machines
from sim.metrics import TIME_FORMAT, arrival_window, size_masks, wait_by_size
from sim.simulator import first_submit, load_jobs_csv

HOUR = 3600
DAY = 86400


def as_arrays(jobs):
    """Turn the list of job dicts into three NumPy arrays: arrival (s), GPUs, runtime (s)."""
    arrival = np.array([j["arrival"] for j in jobs], dtype=np.int64)
    gpus = np.array([j["num_gpus"] for j in jobs], dtype=np.int64)
    runtime = np.array([j["runtime"] for j in jobs], dtype=np.int64)
    return arrival, gpus, runtime


def arrival_stats(arrival):
    """How fast jobs arrive, and how bursty the arrivals are.

    Counts the jobs that arrive in each hour (hour 0 starts at the first job).
    Variance-to-mean ratio of those hourly counts: about 1 if jobs arrived
    at random (a Poisson process); much more than 1 means bursts.
    """
    per_hour = np.bincount(arrival // HOUR)
    per_day = np.bincount(arrival // DAY)
    gaps = np.diff(np.sort(arrival))
    return {
        "jobs": len(arrival),
        "days from first to last arrival": arrival.max() / DAY,
        "jobs per day (mean)": per_day.mean(),
        "jobs per day (min / max)": (int(per_day.min()), int(per_day.max())),
        "jobs per hour (mean)": per_hour.mean(),
        "jobs in the busiest hour": int(per_hour.max()),
        "hours with no arrival (%)": (per_hour == 0).mean() * 100,
        "variance / mean of jobs per hour": per_hour.var() / per_hour.mean(),
        "mean gap between arrivals (min)": gaps.mean() / 60,
        "median gap between arrivals (s)": float(np.median(gaps)),
    }


def size_groups(gpus, runtime):
    """Share of jobs, and share of GPU-hours, in each job-size group.

    Returns a list of (group name, job count, % of jobs, % of GPU-hours).
    """
    gpu_seconds = gpus * runtime
    total = gpu_seconds.sum()
    rows = []
    for name, in_group in size_masks(gpus):
        rows.append((
            name,
            int(in_group.sum()),
            in_group.mean() * 100,
            gpu_seconds[in_group].sum() / total * 100,
        ))
    return rows


def runtime_stats(runtime):
    """Runtime percentiles in minutes, plus the longest job in days."""
    minutes = runtime / 60
    stats = {f"p{p} (min)": float(np.percentile(minutes, p)) for p in (25, 50, 75, 90, 99)}
    stats["longest (days)"] = runtime.max() / DAY
    return stats


def average_demand(arrival, gpus, runtime):
    """Average number of GPUs that must be busy to do all the work.

    Total GPU-seconds divided by the length of the trace. The trace length
    runs from the first arrival to the last end if no job ever waited, which
    is the shortest makespan possible.
    """
    window = (arrival + runtime).max()
    return (gpus * runtime).sum() / window, window


def zero_wait_busy(arrival, gpus, runtime, step=HOUR):
    """GPUs busy at the start of each hour if every job started the moment it arrived.

    This is the demand curve: how many GPUs the jobs want over time, before
    any queueing. Where it is above a cluster's size, some jobs must wait.

    Each job adds its GPUs at arrival and removes them at arrival + runtime.
    At the same second, removals come before additions (as in the simulator).
    """
    times = np.concatenate([arrival, arrival + runtime])
    deltas = np.concatenate([gpus, -gpus])
    order = np.lexsort((deltas, times))   # sort by time, then removals (negative) first
    times, busy = times[order], np.cumsum(deltas[order])

    samples = np.arange(0, times.max() + 1, step)
    # Last event at or before each sample time; before the first event, nothing is busy.
    idx = np.searchsorted(times, samples, side="right") - 1
    return samples, np.where(idx >= 0, busy[np.maximum(idx, 0)], 0)


def gpus_for_load(demand, target):
    """Cluster size (GPUs) that would run at the target average load."""
    return demand / target


def by_week(arrival, samples, busy):
    """Jobs arriving and mean zero-wait demand (GPUs) in each 7-day block.

    Shows whether the load is steady or changes over the trace.
    Returns a list of (week number, jobs, mean GPUs busy).
    """
    week = 7 * DAY
    jobs = np.bincount(arrival // week, minlength=samples.max() // week + 1)
    rows = []
    for w in range(len(jobs)):
        in_week = (samples >= w * week) & (samples < (w + 1) * week)
        rows.append((w, int(jobs[w]), float(busy[in_week].mean()) if in_week.any() else 0.0))
    return rows


def real_waits(path):
    """The real Philly cluster's wait for each job, in seconds: first_start - submit_time.

    Same order as load_jobs_csv (file order). Returns None if jobs.csv was
    made before trace.py saved first_start.
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if "first_start" not in rows[0]:
        return None
    return np.array([
        (datetime.strptime(r["first_start"], TIME_FORMAT)
         - datetime.strptime(r["submit_time"], TIME_FORMAT)).total_seconds()
        for r in rows
    ])


def print_wait_table(rows):
    """Print rows from sim.metrics.wait_by_size."""
    print(f"  {'group':<10}{'jobs':>9}{'> 1 min':>10}{'> 10 min':>10}{'median (min)':>14}{'p90 (min)':>11}")
    for name, n, over1, over10, median, p90 in rows:
        print(f"  {name:<10}{n:>9,}{over1:>9.1f}%{over10:>9.1f}%{median:>14.1f}{p90:>11.1f}")


def main():
    parser = argparse.ArgumentParser(description="Describe the workload and the load on each cluster option.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", nargs="+", help="cluster options, e.g. data/machines_log.csv")
    args = parser.parse_args()

    arrival, gpus, runtime = as_arrays(load_jobs_csv(args.jobs))

    print("== Arrivals")
    for name, value in arrival_stats(arrival).items():
        print(f"  {name}: {value:,.2f}" if isinstance(value, float) else f"  {name}: {value}")

    print("== Job sizes")
    print(f"  {'group':<10}{'jobs':>9}{'% jobs':>9}{'% GPU-hours':>13}")
    for name, count, pct_jobs, pct_hours in size_groups(gpus, runtime):
        print(f"  {name:<10}{count:>9,}{pct_jobs:>8.1f}%{pct_hours:>12.1f}%")
    print(f"  largest job: {gpus.max()} GPUs")

    print("== Runtimes")
    for name, value in runtime_stats(runtime).items():
        print(f"  {name}: {value:,.1f}")

    demand, window = average_demand(arrival, gpus, runtime)
    samples, busy = zero_wait_busy(arrival, gpus, runtime)
    print("== Demand")
    print(f"  total GPU-hours: {(gpus * runtime).sum() / HOUR:,.0f} over {window / DAY:.1f} days")
    print(f"  average GPUs busy: {demand:,.0f}")
    print(f"  zero-wait demand per hour: median {np.median(busy):,.0f}, "
          f"p95 {np.percentile(busy, 95):,.0f}, peak {busy.max():,} GPUs")

    print("== Load on each cluster option")
    for path in args.machines:
        capacity = sum(load_machines(path).values())
        over = (busy > capacity).mean() * 100
        print(f"  {os.path.basename(path)}: {capacity:,} GPUs, average load {demand / capacity:.1%}, "
              f"hours where zero-wait demand is above capacity: {over:.1f}%")

    print("== Cluster size for a target average load (whole trace)")
    for target in (0.60, 0.75, 0.90):
        size = gpus_for_load(demand, target)
        print(f"  {target:.0%}: {size:,.0f} GPUs, hours where zero-wait demand is above it: "
              f"{(busy > size).mean() * 100:.1f}%")

    main_capacity = sum(load_machines(args.machines[0]).values())
    start = datetime.strptime(first_submit(args.jobs), "%Y-%m-%d %H:%M:%S")
    print(f"== By week (load on {os.path.basename(args.machines[0])}, {main_capacity:,} GPUs)")
    print(f"  {'week of':<12}{'jobs':>8}{'mean GPUs busy':>16}{'load':>8}")
    for w, count, mean_busy in by_week(arrival, samples, busy):
        day = (start + timedelta(weeks=w)).date()
        print(f"  {day!s:<12}{count:>8,}{mean_busy:>16,.0f}{mean_busy / main_capacity:>8.0%}")

    wait = real_waits(args.jobs)
    if wait is None:
        print("== Real wait: jobs.csv has no first_start column; re-run sim.trace to add it")
        return
    busy_weeks = arrival_window(arrival, first_submit(args.jobs))
    print(f"== Real wait on the Philly cluster (first start - submit), busy weeks only")
    print(f"  jobs whose first start is before their submit time: {(wait < 0).sum():,}")
    print_wait_table(wait_by_size(wait, gpus, busy_weeks))


if __name__ == "__main__":
    main()
