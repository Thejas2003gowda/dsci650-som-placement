"""Event-driven simulator: replay jobs on a cluster with one strict queue.

Only two things ever change the cluster: a job arrives, or a job finishes.
The simulator jumps from one of these events to the next instead of
ticking every second.

Queue order:
  fifo  first come, first served
  sjf   shortest estimated runtime first (sim/estimator.py: the user's mean
        runtime of jobs that already finished); estimated once, at arrival
Both are strict: jobs start from the front of the queue until one doesn't fit.

Run from the repository root:
    python3 -m sim.simulator data/jobs.csv data/machines_log.csv data/results_fifo_log.csv
Options: --locality (jobs that fit on one machine must run on one machine)
         --fit best_fit | random (default least_loaded; see sim/cluster.py)
         --queue sjf (default fifo)   --seed N (for --fit random)
"""

import argparse
import csv
import heapq
from collections import deque
from datetime import datetime

import numpy as np

from sim import metrics
from sim.cluster import FITS, Cluster
from sim.estimator import RuntimeEstimator
from sim.machines import load_machines

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Event kinds. At the same second, finishes (0) come before arrivals (1),
# so GPUs freed at that second can be used by a job arriving then.
FINISH = 0
ARRIVE = 1

RESULT_COLUMNS = ["job_id", "num_gpus", "arrival", "start", "end", "wait", "jct"]
QUEUES = ("fifo", "sjf")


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
        self.jobs = jobs
        self.estimator = estimator
        self.fifo = deque()
        self.heap = []   # SJF: (estimated runtime, arrival, index), smallest first

    def __len__(self):
        return len(self.fifo) if self.kind == "fifo" else len(self.heap)

    def push(self, i):
        if self.kind == "fifo":
            self.fifo.append(i)
        else:
            job = self.jobs[i]
            # Estimated now, from jobs finished before this arrival: no future data.
            guess = self.estimator.estimate(job.get("user"))
            heapq.heappush(self.heap, (guess, job["arrival"], i))

    def front(self):
        return self.fifo[0] if self.kind == "fifo" else self.heap[0][2]

    def pop(self):
        return self.fifo.popleft() if self.kind == "fifo" else heapq.heappop(self.heap)[2]


def simulate(jobs, machines, locality=False, fit="least_loaded", queue="fifo", seed=0):
    """Replay jobs on the cluster with one strict queue.

    jobs: list of dicts with job_id, arrival, num_gpus, runtime (and user for sjf).
    machines: {machine: GPU count}.
    locality, fit, seed: how the cluster places a job (see sim/cluster.py).
    queue: "fifo" or "sjf".
    Returns one result per job: arrival, start, end, wait and jct (seconds).
    """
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

    while events:
        now, kind, i = heapq.heappop(events)
        if kind == FINISH:
            cluster.release(running.pop(i))
            assert end[i] is None, f"job {i} finished twice"
            end[i] = now
            estimator.observe(jobs[i].get("user"), jobs[i]["runtime"])
        else:
            waiting.push(i)

        # Strict queue: start jobs from the front until one doesn't fit.
        while waiting:
            placement = cluster.place(jobs[waiting.front()]["num_gpus"])
            if placement is None:
                break
            j = waiting.pop()
            assert start[j] is None, f"job {j} started twice"
            running[j] = placement
            start[j] = now
            heapq.heappush(events, (now + jobs[j]["runtime"], FINISH, j))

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
    parser.add_argument("--fit", choices=FITS, default="least_loaded", help="which machine a one-machine job gets")
    parser.add_argument("--queue", choices=QUEUES, default="fifo", help="queue order")
    parser.add_argument("--seed", type=int, default=0, help="random seed (used by --fit random)")
    args = parser.parse_args()

    machines = load_machines(args.machines)
    results = simulate(load_jobs_csv(args.jobs), machines, locality=args.locality, fit=args.fit,
                       queue=args.queue, seed=args.seed)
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
