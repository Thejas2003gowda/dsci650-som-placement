"""Run the multi-agent experiments (one-process mode) in parallel and save one row per run.

  rq1  number of agents: k = 2, 3, 4, 5 at tau = 60 s, FIFO and SJF,
       on each cluster given, for all 4 designs (inside x share, decision D19)
  rq2  staleness: tau = 10, 60, 300, 900, 3600 s at k = 5, SJF, 93% cluster,
       best-fit inside, both summaries

Every design runs with seeds 0-2. The seed sets the map's random start (designs
with a SOM) and which machines each agent starts with. Machines of the same
size are interchangeable, so designs without a SOM usually give the same
result for every seed: that shows the starting split does not matter, but
it is not a measure of spread.
One-process mode gives the same schedule as MPI (scripts/check_mpi_equals_local.py)
and is faster to sweep; MPI is used for the timing of the exchange.

Experiment A: the "hist" summary (job-size histogram) instead of the SOM, with
best-fit inside each agent; compare with scripts/compare_summaries.py.

Run from the repository root:
    python3 -m scripts.run_agents rq1 data/jobs.csv data/machines_log.csv data/machines_log_93.csv
    python3 -m scripts.run_agents rq2 data/jobs.csv data/machines_log_93.csv
    python3 -m scripts.run_agents rq1 data/jobs.csv data/machines_log.csv data/machines_log_93.csv \
        --inside best_fit --share hist --out results/agents_hist.csv
"""

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from sim import metrics
from sim.agents import INSIDE, SHARE, run_local
from sim.machines import load_machines
from sim.simulator import first_submit, load_jobs_csv

SEEDS = (0, 1, 2)
SHARES = ("demand", "som")    # default: the designs of rq1/rq2; "hist" (experiment A) only when asked
KS = (2, 3, 4, 5)
TAUS = (10, 60, 300, 900, 3600)

JOBS = None
FIRST = None


def load_worker(jobs_path):
    global JOBS, FIRST
    JOBS = load_jobs_csv(jobs_path)
    FIRST = first_submit(jobs_path)


def configs(experiment, cluster_paths, insides=INSIDE, shares=SHARES):
    """(experiment, cluster, k, tau, inside, share, queue, seed) for every run."""
    runs = []
    if experiment == "rq1":
        for path in cluster_paths:
            for queue in ("fifo", "sjf"):
                for k in KS:
                    for inside in insides:
                        for share in shares:
                            for seed in SEEDS:
                                runs.append(("rq1", path, k, 60, inside, share, queue, seed))
    else:
        for path in cluster_paths:
            for tau in TAUS:
                for share in shares:
                    for seed in SEEDS:
                        runs.append(("rq2", path, 5, tau, "best_fit", share, "sjf", seed))
    return runs


def run_one(config):
    experiment, path, k, tau, inside, share, queue, seed = config
    machines = load_machines(path)
    began = time.perf_counter()
    results, stats = run_local(JOBS, machines, k=k, tau=tau, inside=inside, share=share, queue=queue, seed=seed)
    seconds = time.perf_counter() - began
    capacity = sum(machines.values())
    row = {"experiment": experiment, "cluster": os.path.basename(path), "gpus": capacity, "k": k, "tau": tau,
           "inside": inside, "share": share, "queue": queue, "seed": seed}
    row.update(metrics.result_row(results, capacity, FIRST))
    row.update({
        "exchanges": stats["exchanges"],
        "summary_bytes_per_exchange": stats["summary_bytes"] / max(stats["exchanges"], 1),
        "machines_moved": stats["machines_moved"],
        "changed_cells_share": stats["changed_cells_share"],
        "seconds_to_run": seconds,
    })
    return row


def print_summary(rows):
    """Median over seeds (and the range) of: mean wait, % waiting over 10 min (all, 5-8 GPU jobs), median JCT."""
    keys = sorted({(r["cluster"], r["queue"], r["k"], r["tau"], r["inside"], r["share"]) for r in rows})
    print(f"{'cluster':<22}{'queue':<6}{'k':>3}{'tau':>6}  {'inside':<9}{'share':<7}"
          f"{'mean wait [min-max]':>24}{'>10 min %':>11}{'5-8 GPU >10 %':>15}{'median JCT':>12}{'KB/exch':>9}")
    for key in keys:
        group = [r for r in rows if (r["cluster"], r["queue"], r["k"], r["tau"], r["inside"], r["share"]) == key]
        med = {c: float(np.median([g[c] for g in group]))
               for c in ("mean_wait_min", "over10_pct", "over10_5to8_pct", "median_jct_min", "summary_bytes_per_exchange")}
        cluster, queue, k, tau, inside, share = key
        waits = [g["mean_wait_min"] for g in group]
        wait_text = f"{med['mean_wait_min']:.1f} [{min(waits):.1f}-{max(waits):.1f}]"
        print(f"{cluster:<22}{queue:<6}{k:>3}{tau:>6g}  {inside:<9}{share:<7}{wait_text:>24}"
              f"{med['over10_pct']:>11.1f}{med['over10_5to8_pct']:>15.1f}{med['median_jct_min']:>12.1f}"
              f"{med['summary_bytes_per_exchange'] / 1000:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description="Run the multi-agent experiments.")
    parser.add_argument("experiment", choices=("rq1", "rq2"))
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("clusters", nargs="+", help="cluster files")
    parser.add_argument("--inside", nargs="+", choices=INSIDE, default=list(INSIDE),
                        help="rq1 only: which inside designs to run (default: all)")
    parser.add_argument("--share", nargs="+", choices=SHARE, default=list(SHARES),
                        help="which summaries to run (default: demand som)")
    parser.add_argument("--out", default=None, help="CSV to write (default results/agents_<experiment>.csv)")
    parser.add_argument("--workers", type=int, default=None,
                        help="how many CPU cores to use (default: all). Fewer = slower and quieter, same results")
    args = parser.parse_args()
    out = args.out or f"results/agents_{args.experiment}.csv"

    runs = configs(args.experiment, args.clusters, insides=args.inside, shares=args.share)
    workers = args.workers or os.cpu_count()
    print(f"{len(runs)} runs on {workers} cores (several minutes)", flush=True)
    with Pool(processes=workers, initializer=load_worker, initargs=(args.jobs,)) as pool:
        slow_first = sorted(runs, key=lambda r: (-r[2], r[3]))   # many agents and short tau first
        rows = pool.map(run_one, slow_first, chunksize=1)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows)
    print(f"written to: {out}")


if __name__ == "__main__":
    main()
