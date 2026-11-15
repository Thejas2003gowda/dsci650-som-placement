"""Metrics over per-job results: JCT and wait overall and by job size, and GPU utilization.

Every function takes NumPy arrays of seconds, one entry per job. A boolean
mask `include` picks which jobs count, for example only jobs that arrived
in the busy weeks (see arrival_window). The same functions measure the
simulator's results and the real cluster's waits, so the two compare fairly.
"""

from datetime import datetime

import numpy as np

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Busy weeks of the Philly trace (scripts/workload.py, "By week"): from here
# to here, the real cluster ran at 68-85% average load. Jobs arriving before
# are warm-up; jobs arriving after are cool-down. Both are still simulated.
BUSY_FROM = "2017-09-25 00:00:00"
BUSY_TO = "2017-11-20 00:00:00"

# Same job-size groups as the Philly paper (Jeon et al., ATC 2019).
SIZE_GROUPS = [("1 GPU", 1, 1), ("2-4 GPUs", 2, 4), ("5-8 GPUs", 5, 8), (">8 GPUs", 9, None)]


def size_masks(gpus):
    """List of (group name, boolean mask of jobs in that group)."""
    masks = []
    for name, low, high in SIZE_GROUPS:
        mask = (gpus >= low) if high is None else ((gpus >= low) & (gpus <= high))
        masks.append((name, mask))
    return masks


def window_seconds(first_submit, start_text=BUSY_FROM, end_text=BUSY_TO):
    """The window [start, end) in simulator seconds (seconds after first_submit)."""
    zero = datetime.strptime(first_submit, TIME_FORMAT)
    lo = (datetime.strptime(start_text, TIME_FORMAT) - zero).total_seconds()
    hi = (datetime.strptime(end_text, TIME_FORMAT) - zero).total_seconds()
    return lo, hi


def arrival_window(arrival, first_submit, start_text=BUSY_FROM, end_text=BUSY_TO):
    """Mask of jobs that arrived in [start, end).

    arrival: seconds after the first job's submit time (as in the simulator).
    first_submit: that first submit time, as text.
    """
    lo, hi = window_seconds(first_submit, start_text, end_text)
    return (arrival >= lo) & (arrival < hi)


def wait_by_size(wait, gpus, include):
    """Wait statistics per size group, plus all jobs.

    Returns a list of (group, jobs, % waiting over 1 min, % over 10 min,
    median wait in min, p90 wait in min). The 10-minute mark is the one the
    Philly paper uses for its queueing-delay results.
    """
    rows = []
    for name, mask in size_masks(gpus) + [("all", np.ones_like(include))]:
        w = wait[mask & include] / 60
        if len(w) == 0:
            rows.append((name, 0, 0.0, 0.0, 0.0, 0.0))
            continue
        rows.append((
            name,
            len(w),
            (w > 1).mean() * 100,
            (w > 10).mean() * 100,
            float(np.median(w)),
            float(np.percentile(w, 90)),
        ))
    return rows


def gpu_utilization(start, end, gpus, capacity, t0, t1):
    """Share of the cluster's GPU-time that was busy between t0 and t1.

    Each job adds GPUs x (the part of its run that falls inside [t0, t1]).
    Counts every job, including warm-up jobs still running in the window.
    """
    overlap = np.clip(np.minimum(end, t1) - np.maximum(start, t0), 0, None)
    return float((gpus * overlap).sum() / (capacity * (t1 - t0)))


def summary(arrival, start, end, gpus, include):
    """Headline numbers over the included jobs (times in minutes)."""
    jct = (end - arrival)[include] / 60
    wait = (start - arrival)[include] / 60
    return {
        "jobs": int(include.sum()),
        "median JCT (min)": float(np.median(jct)),
        "p99 JCT (min)": float(np.percentile(jct, 99)),
        "mean wait (min)": float(wait.mean()),
        "jobs that waited (%)": float((wait > 0).mean() * 100),
    }


def result_row(results, capacity, first_submit):
    """The standard numbers for one run, over busy-week jobs (used by the experiment scripts)."""
    arrival, start, end, gpus = (np.array([r[k] for r in results]) for k in ("arrival", "start", "end", "num_gpus"))
    busy = arrival_window(arrival, first_submit)
    lo, hi = window_seconds(first_submit)
    head = summary(arrival, start, end, gpus, busy)
    groups = {name: over10 for name, _, _, over10, _, _ in wait_by_size(start - arrival, gpus, busy)}
    return {
        "jobs": head["jobs"],
        "median_jct_min": head["median JCT (min)"], "p99_jct_min": head["p99 JCT (min)"],
        "mean_wait_min": head["mean wait (min)"], "waited_pct": head["jobs that waited (%)"],
        "over10_pct": groups["all"], "over10_1gpu_pct": groups["1 GPU"], "over10_2to4_pct": groups["2-4 GPUs"],
        "over10_5to8_pct": groups["5-8 GPUs"], "over10_over8_pct": groups[">8 GPUs"],
        "utilization_pct": gpu_utilization(start, end, gpus, capacity, lo, hi) * 100,
    }
