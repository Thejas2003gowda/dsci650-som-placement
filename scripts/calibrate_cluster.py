"""Find the cluster size at which simulated waits look like the real Philly cluster's.

On the full log cluster, even FIFO + locality + best-fit lets far fewer jobs
wait than the real cluster did (the simulator has no team quotas and no
start-up delay). A slightly smaller cluster adds the missing waiting. This
script shrinks the cluster step by step (same mix of machine sizes) and
prints, for jobs arriving in the busy weeks, the share waiting over 10 min
(the Philly paper's mark) next to the real share.

Writes each smaller cluster as data/machines_log_<percent>.csv.

Run from the repository root:
    python3 -m scripts.calibrate_cluster data/jobs.csv data/machines_log.csv
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np

from scripts.workload import real_waits
from sim.machines import load_machines, shrink, write_machines
from sim.metrics import arrival_window
from sim.simulator import first_submit, load_jobs_csv, simulate

FRACTIONS = (1.00, 0.97, 0.96, 0.95, 0.94, 0.93, 0.90)
SEED = 0

JOBS = None   # loaded once per worker process (see load_worker)


def load_worker(jobs_path):
    global JOBS
    JOBS = load_jobs_csv(jobs_path)


def run(machines):
    """Waits (s) for every job under FIFO + locality + best-fit."""
    results = simulate(JOBS, machines, locality=True, fit="best_fit", queue="fifo")
    return np.array([r["wait"] for r in results])


def describe_waits(wait, include):
    w = wait[include] / 60
    return f"{(w > 10).mean() * 100:6.1f}%{np.median(w):9.1f}{np.percentile(w, 90):9.1f}"


def main():
    parser = argparse.ArgumentParser(description="Calibrate the cluster size to the real waits.")
    parser.add_argument("jobs", help="clean jobs with first_start, e.g. data/jobs.csv")
    parser.add_argument("machines", help="cluster to shrink, e.g. data/machines_log.csv")
    args = parser.parse_args()

    machines = load_machines(args.machines)
    jobs = load_jobs_csv(args.jobs)
    arrival = np.array([j["arrival"] for j in jobs])
    busy = arrival_window(arrival, first_submit(args.jobs))

    clusters = []
    stem = os.path.splitext(args.machines)[0]
    for fraction in FRACTIONS:
        small = shrink(machines, fraction, seed=SEED)
        path = f"{stem}_{round(fraction * 100)}.csv"
        if fraction < 1:
            write_machines(small, path)
        clusters.append((fraction, path, small))

    with Pool(initializer=load_worker, initargs=(args.jobs,)) as pool:
        waits = pool.map(run, [small for _, _, small in clusters])

    print("Jobs arriving in the busy weeks; FIFO + locality + best-fit")
    print(f"  {'cluster':<28}{'GPUs':>6}{'> 10 min':>9}{'median':>9}{'p90':>9}   (wait, minutes)")
    real = real_waits(args.jobs)
    if real is not None:
        print(f"  {'real Philly cluster':<28}{'':>6}{describe_waits(real, busy)}")
    for (fraction, path, small), wait in zip(clusters, waits):
        name = f"{os.path.basename(path)} ({fraction:.0%})"
        print(f"  {name:<28}{sum(small.values()):>6,}{describe_waits(wait, busy)}")


if __name__ == "__main__":
    main()
