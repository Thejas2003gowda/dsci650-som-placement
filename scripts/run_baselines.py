"""Run every single-agent scheduler on one or more clusters and save one row per run.

Schedulers (all with the locality rule, except the Update I model):
  fifo / sjf     x  least_loaded, best_fit, size_rule   (deterministic: one run each)
  fifo / sjf     x  random sampling, som 10 x 10         (seeds 0-9: 10 runs each)
  fifo_backfill  x  best_fit, size_rule, som 10 x 10     (least_loaded and random are
                                                          left out: very slow with
                                                          backfill, and already far
                                                          behind under fifo and sjf)
  fifo + least_loaded without locality                   (the Update I model)

Runs are independent, so they run in parallel, one per CPU core
(multiprocessing). Nothing is shared between runs: each worker loads the
jobs once and returns its numbers; only the main process writes the file.

Metrics are for jobs arriving in the busy weeks (sim/metrics.py).

Run from the repository root:
    python3 -m scripts.run_baselines data/jobs.csv data/machines_log.csv data/machines_log_93.csv
"""

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from sim import metrics
from sim.machines import load_machines
from sim.simulator import first_submit, load_jobs_csv, simulate

SEEDS = range(10)

COLUMNS = [
    "cluster", "gpus", "queue", "fit", "locality", "seed", "jobs",
    "median_jct_min", "p99_jct_min", "mean_wait_min", "waited_pct",
    "over10_pct", "over10_1gpu_pct", "over10_2to4_pct", "over10_5to8_pct", "over10_over8_pct",
    "utilization_pct", "seconds_to_run",
]

JOBS = None        # loaded once per worker process
FIRST = None


def load_worker(jobs_path):
    global JOBS, FIRST
    JOBS = load_jobs_csv(jobs_path)
    FIRST = first_submit(jobs_path)


def configs(cluster_paths):
    """Every (cluster, queue, fit, locality, seed) to run."""
    runs = []
    for path in cluster_paths:
        runs.append((path, "fifo", "least_loaded", False, 0))
        for queue in ("fifo", "sjf"):
            for fit in ("least_loaded", "best_fit", "size_rule"):
                runs.append((path, queue, fit, True, 0))
            for fit in ("random", "som"):
                for seed in SEEDS:
                    runs.append((path, queue, fit, True, seed))
        for fit in ("best_fit", "size_rule"):
            runs.append((path, "fifo_backfill", fit, True, 0))
        for seed in SEEDS:
            runs.append((path, "fifo_backfill", "som", True, seed))
    return runs


def run_one(config):
    """Simulate one configuration and return its row of numbers."""
    path, queue, fit, locality, seed = config
    machines = load_machines(path)
    began = time.perf_counter()
    results = simulate(JOBS, machines, locality=locality, fit=fit, queue=queue, seed=seed)
    seconds = time.perf_counter() - began

    capacity = sum(machines.values())
    row = {"cluster": os.path.basename(path), "gpus": capacity, "queue": queue, "fit": fit,
           "locality": locality, "seed": seed}
    row.update(metrics.result_row(results, capacity, FIRST))
    row["seconds_to_run"] = seconds
    return row


def print_summary(rows):
    """One line per scheduler and cluster; random sampling as median [25th-75th percentile] over seeds."""
    print(f"{'cluster':<22}{'queue':<14}{'fit':<14}{'locality':<10}{'mean wait (min)':>30}{'> 10 min (%)':>24}{'util (%)':>24}")
    keys = sorted({(r["cluster"], r["queue"], r["fit"], r["locality"]) for r in rows})
    for key in keys:
        group = [r for r in rows if (r["cluster"], r["queue"], r["fit"], r["locality"]) == key]

        def cell(column):
            values = np.array([r[column] for r in group])
            if len(values) == 1:
                return f"{values[0]:,.1f}"
            q1, q2, q3 = np.percentile(values, [25, 50, 75])
            return f"{q2:,.1f} [{q1:,.1f}-{q3:,.1f}]"

        cluster, queue, fit, locality = key
        print(f"{cluster:<22}{queue:<14}{fit:<14}{str(locality):<10}{cell('mean_wait_min'):>30}"
              f"{cell('over10_pct'):>24}{cell('utilization_pct'):>24}")


def main():
    parser = argparse.ArgumentParser(description="Run all baseline schedulers.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("clusters", nargs="+", help="cluster files, e.g. data/machines_log.csv")
    parser.add_argument("--out", default="results/baselines.csv", help="where to write one row per run")
    args = parser.parse_args()

    runs = configs(args.clusters)
    print(f"{len(runs)} runs on {os.cpu_count()} cores (a few minutes)")
    with Pool(initializer=load_worker, initargs=(args.jobs,)) as pool:
        # Longest runs first, so no core sits idle at the end; one at a time per worker.
        slow_first = sorted(runs, key=lambda r: (r[1] != "fifo_backfill", r[2] != "som"))
        rows = pool.map(run_one, slow_first, chunksize=1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows)
    print(f"written to: {args.out}")


if __name__ == "__main__":
    main()
