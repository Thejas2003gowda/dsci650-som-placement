"""Compare the simulator's waits with the real Philly cluster's waits.

Answers "did you check what is happening?": if the simulator lets jobs start
much sooner than the real cluster did, its scheduler comparisons are too easy.

Runs strict FIFO on one cluster option three ways:
  no locality              any job can be split over any free GPUs (Update I model)
  locality, least-loaded   a job that fits on one machine must run on one; emptiest machine
  locality, best-fit       same rule; fullest machine that still has room
and prints the wait by job size for jobs that arrived in the busy weeks,
next to the real wait (first start - submit) if jobs.csv has first_start.

Run from the repository root:
    python3 -m scripts.compare_waits data/jobs.csv data/machines_log.csv
"""

import argparse

import numpy as np

from scripts.workload import print_wait_table, real_waits
from sim.machines import load_machines
from sim.metrics import BUSY_FROM, BUSY_TO, arrival_window, wait_by_size
from sim.simulator import first_submit, load_jobs_csv, simulate

SETUPS = [
    ("no locality", False, "least_loaded"),
    ("locality, least-loaded", True, "least_loaded"),
    ("locality, best-fit", True, "best_fit"),
]


def main():
    parser = argparse.ArgumentParser(description="Simulated vs real waits, by job size.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", help="cluster option, e.g. data/machines_log.csv")
    args = parser.parse_args()

    jobs = load_jobs_csv(args.jobs)
    machines = load_machines(args.machines)
    arrival = np.array([j["arrival"] for j in jobs])
    gpus = np.array([j["num_gpus"] for j in jobs])
    busy = arrival_window(arrival, first_submit(args.jobs))
    print(f"Jobs arriving {BUSY_FROM[:10]} to {BUSY_TO[:10]}: {busy.sum():,} of {len(jobs):,}")

    wait = real_waits(args.jobs)
    if wait is None:
        print("== Real Philly cluster: no first_start column in jobs.csv; re-run sim.trace to add it")
    else:
        print("== Real Philly cluster")
        print_wait_table(wait_by_size(wait, gpus, busy))

    for name, locality, fit in SETUPS:
        results = simulate(jobs, machines, locality=locality, fit=fit)
        sim_wait = np.array([r["wait"] for r in results])
        print(f"== Simulated, strict FIFO, {name}")
        print_wait_table(wait_by_size(sim_wait, gpus, busy))


if __name__ == "__main__":
    main()
