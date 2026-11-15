"""Event-driven simulator: replay jobs on a cluster with one strict queue.

Only two things ever change the cluster: a job arrives, or a job finishes.
The simulator jumps from one of these events to the next instead of
ticking every second.

Queue order:
  fifo           first come, first served
  sjf            shortest estimated runtime first (sim/estimator.py: the user's
                 mean runtime of jobs that already finished); estimated once, at arrival
  fifo_backfill  first come, first served, but when the front job doesn't fit,
                 later jobs among the first BACKFILL_WINDOW that do fit may start
fifo and sjf are strict: jobs start from the front of the queue until one doesn't fit.

Placement (fit): least_loaded, best_fit, random (sim/cluster.py), or
  som        a self-organizing map groups similar jobs; each map cell owns
             machines; a job goes to its cell's machines first (sim/som_placement.py)
  size_rule  the same machinery with 4 fixed groups by job size instead of a
             learned map (the ablation for "what is the SOM doing")

Run from the repository root:
    python3 -m sim.simulator data/jobs.csv data/machines_log.csv data/results_fifo_log.csv
Options: --locality (jobs that fit on one machine must run on one machine)
         --fit best_fit | random | som | size_rule (default least_loaded)
         --queue sjf | fifo_backfill (default fifo)
         --seed N (for --fit random and som)   --som-size N (map is N x N, default 10)
"""

import argparse
import csv
import heapq
from collections import deque
from datetime import datetime
from itertools import islice

import numpy as np

from sim import metrics
from sim.cluster import FITS, Cluster
from sim.estimator import RuntimeEstimator
from sim.machines import load_machines
from sim.som_placement import SizeRulePlacer, SomPlacer

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Event kinds. At the same second, finishes (0) come before arrivals (1),
# so GPUs freed at that second can be used by a job arriving then.
FINISH = 0
ARRIVE = 1

RESULT_COLUMNS = ["job_id", "num_gpus", "arrival", "start", "end", "wait", "jct"]
QUEUES = ("fifo", "sjf", "fifo_backfill")
PLACERS = ("som", "size_rule")
ALL_FITS = FITS + PLACERS
BACKFILL_WINDOW = 64   # how far down the queue backfill looks; bounds the cost per event


def load_jobs_csv(path):
    """Read data/jobs.csv into a list of jobs.

    Each job: job_id, user, vc, num_gpus, runtime (seconds, from
    runtime_gpu) and arrival (seconds after the first job in the trace arrived).
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    submits = [datetime.strptime(row["submit_time"], TIME_FORMAT) for row in rows]
    first = min(submits)
    return [
        {
            "job_id": row["job_id"],
            "user": row["user"],
            "vc": row["vc"],
            "num_gpus": int(row["num_gpus"]),
            "runtime": int(row["runtime_gpu"]),
            "arrival": int((submit - first).total_seconds()),
        }
        for row, submit in zip(rows, submits)
    ]


def first_submit(path):
    """Submit time of the earliest job in jobs.csv, as text. Arrival 0 is this time."""
    with open(path, newline="") as f:
        return min(row["submit_time"] for row in csv.DictReader(f))


class JobQueue:
    """Waiting jobs, in FIFO or SJF order. Holds job indexes."""

    def __init__(self, kind, jobs, estimator):
        assert kind in QUEUES, f"queue must be one of {QUEUES}"
        self.kind = kind
        self.is_fifo = kind != "sjf"
        self.jobs = jobs
        self.estimator = estimator
        self.fifo = deque()
        self.heap = []   # SJF: (estimated runtime, arrival, index), smallest first

    def __len__(self):
        return len(self.fifo) if self.is_fifo else len(self.heap)

    def push(self, i):
        if self.is_fifo:
            self.fifo.append(i)
        else:
            job = self.jobs[i]
            # Estimated now, from jobs finished before this arrival: no future data.
            guess = self.estimator.estimate(job.get("user"))
            heapq.heappush(self.heap, (guess, job["arrival"], i))

    def front(self):
        return self.fifo[0] if self.is_fifo else self.heap[0][2]

    def pop(self):
        return self.fifo.popleft() if self.is_fifo else heapq.heappop(self.heap)[2]

    def window(self, size):
        """The first `size` waiting jobs, in order (fifo_backfill only)."""
        return list(islice(self.fifo, size))

    def remove(self, i):
        """Take job i out of the queue wherever it is (fifo_backfill only)."""
        self.fifo.remove(i)


def make_placer(fit, machines, seed, som_size):
    """The placer for fit="som" or "size_rule"; None for the cluster's own fits."""
    if fit == "som":
        return SomPlacer(machines, rows=som_size, cols=som_size, seed=seed)
    if fit == "size_rule":
        return SizeRulePlacer(machines)
    return None


def simulate(jobs, machines, locality=False, fit="least_loaded", queue="fifo", seed=0,
             som_size=10, placer=None):
    """Replay jobs on the cluster with one queue.

    jobs: list of dicts with job_id, arrival, num_gpus, runtime (and user for sjf, som).
    machines: {machine: GPU count}.
    locality, fit, seed: how the cluster places a job (see sim/cluster.py and above).
    queue: "fifo", "sjf" or "fifo_backfill".
    som_size: the SOM is som_size x som_size cells (fit="som").
    placer: optional, a ready-made placer (lets a script inspect the map afterwards).
    Returns one result per job: arrival, start, end, wait and jct (seconds).
    """
    assert fit in ALL_FITS, f"fit must be one of {ALL_FITS}"
    if placer is None:
        placer = make_placer(fit, machines, seed, som_size)
    if placer is not None:
        # Map placement always keeps small jobs on one machine and packs (best-fit)
        # inside each preferred group of machines.
        cluster = Cluster(machines, locality=True, fit="best_fit", seed=seed)
    else:
        cluster = Cluster(machines, locality=locality, fit=fit, seed=seed)
    estimator = RuntimeEstimator()
    cluster_size = sum(machines.values())
    for job in jobs:
        # Under strict FIFO, a job that can never fit would block everyone forever.
        assert job["num_gpus"] <= cluster_size, f"{job['job_id']} is bigger than the cluster"

    # The heap always hands back the earliest event. Each event is
    # (time, kind, job index); the index makes every event unique, so
    # jobs arriving at the same second keep their order in the file.
    events = [(job["arrival"], ARRIVE, i) for i, job in enumerate(jobs)]
    heapq.heapify(events)

    waiting = JobQueue(queue, jobs, estimator)
    running = {}       # job index -> its placement {machine: GPUs}
    start = [None] * len(jobs)
    end = [None] * len(jobs)

    def try_start(j, now):
        """Start job j now if the cluster can place it. Returns True if it started."""
        prefer = placer.preference(j) if placer is not None else None
        placement = cluster.place(jobs[j]["num_gpus"], prefer=prefer)
        if placement is None:
            return False
        assert start[j] is None, f"job {j} started twice"
        running[j] = placement
        start[j] = now
        heapq.heappush(events, (now + jobs[j]["runtime"], FINISH, j))
        return True

    while events:
        now, kind, i = heapq.heappop(events)
        if placer is not None:
            placer.maybe_rebalance(now)
        if kind == FINISH:
            cluster.release(running.pop(i))
            assert end[i] is None, f"job {i} finished twice"
            end[i] = now
            estimator.observe(jobs[i].get("user"), jobs[i]["runtime"])
        else:
            if placer is not None:
                placer.on_arrival(i, jobs[i], estimator)
            waiting.push(i)

        if queue != "fifo_backfill":
            # Strict queue: start jobs from the front until one doesn't fit.
            while waiting and try_start(waiting.front(), now):
                waiting.pop()
        else:
            # Backfill: try the first BACKFILL_WINDOW jobs in order, start every
            # one that fits; repeat while jobs keep starting (new ones enter the window).
            progress = True
            while progress and waiting:
                progress = False
                for j in waiting.window(BACKFILL_WINDOW):
                    if try_start(j, now):
                        waiting.remove(j)
                        progress = True

    # Safety check: every job started once and finished once.
    assert all(t is not None for t in start) and all(t is not None for t in end), "a job never ran"

    return [
        {
            "job_id": job["job_id"],
            "num_gpus": job["num_gpus"],
            "arrival": job["arrival"],
            "start": start[i],
            "end": end[i],
            "wait": start[i] - job["arrival"],
            "jct": end[i] - job["arrival"],
        }
        for i, job in enumerate(jobs)
    ]


def summarize(results):
    """Headline numbers: job completion time (JCT), waiting and makespan."""
    jct = np.array([r["jct"] for r in results]) / 60     # minutes
    wait = np.array([r["wait"] for r in results]) / 60   # minutes
    return {
        "median JCT (min)": float(np.median(jct)),
        "p99 JCT (min)": float(np.percentile(jct, 99)),
        "mean wait (min)": float(wait.mean()),
        "jobs that waited (%)": float((wait > 0).mean() * 100),
        "makespan (days)": max(r["end"] for r in results) / 86400,
    }


def write_results(results, path):
    """Save one row per job."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description="Run strict FIFO on one cluster option.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", help="cluster option, e.g. data/machines_log.csv")
    parser.add_argument("output", help="where to write per-job results")
    parser.add_argument("--locality", action="store_true", help="jobs that fit on one machine must run on one")
    parser.add_argument("--fit", choices=ALL_FITS, default="least_loaded", help="how jobs are placed")
    parser.add_argument("--queue", choices=QUEUES, default="fifo", help="queue order")
    parser.add_argument("--seed", type=int, default=0, help="random seed (--fit random, som)")
    parser.add_argument("--som-size", type=int, default=10, help="SOM is N x N cells")
    args = parser.parse_args()

    machines = load_machines(args.machines)
    results = simulate(load_jobs_csv(args.jobs), machines, locality=args.locality, fit=args.fit,
                       queue=args.queue, seed=args.seed, som_size=args.som_size)
    write_results(results, args.output)
    print("== All jobs")
    for name, value in summarize(results).items():
        print(f"{name}: {value:,.2f}")

    arrival, start, end, gpus = (np.array([r[k] for r in results]) for k in ("arrival", "start", "end", "num_gpus"))
    busy = metrics.arrival_window(arrival, first_submit(args.jobs))
    lo, hi = metrics.window_seconds(first_submit(args.jobs))
    print(f"== Busy weeks only ({metrics.BUSY_FROM[:10]} to {metrics.BUSY_TO[:10]})")
    for name, value in metrics.summary(arrival, start, end, gpus, busy).items():
        print(f"{name}: {value:,.2f}")
    print(f"GPU utilization (%): {metrics.gpu_utilization(start, end, gpus, sum(machines.values()), lo, hi) * 100:.1f}")
    print(f"written to: {args.output}")


if __name__ == "__main__":
    main()
