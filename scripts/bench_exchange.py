"""RQ3 micro-benchmark: what does one map exchange cost, by method, map size and number of agents?

Every MPI process holds an m x m x d map (d = 3, float64) and they all end up
with the average map. Three ways to do it (decision D9):
  allgather   everyone sends its whole map to everyone (Allgather), then averages
              locally. Each agent receives (k - 1) maps: grows with k.
  allreduce   MPI adds the maps up (Allreduce, sum), each agent divides by k.
              Each agent ends up with one map's worth of data, whatever k is.
  changed     everyone sends only the cells that changed since the last exchange
              (cell index + its d values), with Allgatherv (first an Allgather
              of how many cells each sends). Bytes depend on how many cells change.

Bytes: map data each agent receives, counted at the program level. MPI's own
algorithm may move more or less on the wire (a ring Allreduce, for example,
sends about 2 (k - 1) / k maps per process).

Timing: MPI.Wtime around the exchange only (not setting up the maps); a
barrier before each repetition so all processes start together; 1 warm-up
run, then 5 timed runs of REPS exchanges each; report the median time per
exchange. On one laptop MPI uses shared memory, not a network, so the times
are a lower bound; the byte counts do not depend on the hardware.

Run from the repository root, once per number of agents, for example:
    mpirun -n 4 python3 -m scripts.bench_exchange
Rows are appended to results/bench_exchange.csv (one file for all k).
"""

import argparse
import csv
import os

import numpy as np
from mpi4py import MPI

SIDES = (5, 10, 20, 40)
CHANGED_SHARES = (0.05, 0.25, 1.0)   # share of cells that changed since the last exchange
DIM = 3
REPS = 200
RUNS = 5


def exchange_allgather(comm, weights):
    k = comm.Get_size()
    gathered = np.empty((k,) + weights.shape)
    comm.Allgather(weights, gathered)
    return gathered.mean(axis=0), weights.nbytes * (k - 1)


def exchange_allreduce(comm, weights):
    total = np.empty_like(weights)
    comm.Allreduce(weights, total, op=MPI.SUM)
    return total / comm.Get_size(), weights.nbytes


def exchange_changed(comm, weights, changed):
    """Send only changed cells: index + d values per cell, all float64 (Allgatherv)."""
    k = comm.Get_size()
    flat = weights.reshape(-1, DIM)
    payload = np.empty((len(changed), 1 + DIM))
    payload[:, 0] = changed
    payload[:, 1:] = flat[changed]
    counts = np.array(comm.allgather(payload.size))
    received = np.empty(counts.sum())
    comm.Allgatherv(payload.ravel(), (received, counts))
    # (A real agent would now update those cells; the cost of sending is what we time.)
    return received, payload.nbytes * (k - 1)


def time_method(comm, method, side, share, rng):
    cells = side * side
    weights = rng.random((cells, DIM))
    changed = np.sort(rng.choice(cells, size=max(1, round(share * cells)), replace=False))
    per_run = []
    for run in range(RUNS + 1):                       # run 0 is the warm-up
        comm.Barrier()
        began = MPI.Wtime()
        for _ in range(REPS):
            if method == "allgather":
                _, received = exchange_allgather(comm, weights)
            elif method == "allreduce":
                _, received = exchange_allreduce(comm, weights)
            else:
                _, received = exchange_changed(comm, weights, changed)
        elapsed = comm.allreduce(MPI.Wtime() - began, op=MPI.MAX)   # the slowest process sets the pace
        if run > 0:
            per_run.append(elapsed / REPS)
    return float(np.median(per_run) * 1e3), float(np.min(per_run) * 1e3), float(np.max(per_run) * 1e3), received


def main():
    parser = argparse.ArgumentParser(description="Time one map exchange with MPI.")
    parser.add_argument("--out", default="results/bench_exchange.csv")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    k, rank = comm.Get_size(), comm.Get_rank()
    rng = np.random.default_rng(rank)

    rows = []
    for side in SIDES:
        for method, shares in (("allgather", (1.0,)), ("allreduce", (1.0,)), ("changed", CHANGED_SHARES)):
            for share in shares:
                median, low, high, received = time_method(comm, method, side, share, rng)
                rows.append({"k": k, "map": f"{side}x{side}", "cells": side * side, "method": method,
                             "changed_share": share, "bytes_per_agent": received,
                             "ms_median": median, "ms_min": low, "ms_max": high})
    if rank == 0:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                writer.writeheader()
            writer.writerows(rows)
        print(f"k = {k}")
        for r in rows:
            label = r["method"] + (f" {r['changed_share']:.0%}" if r["method"] == "changed" else "")
            print(f"  {r['map']:<6}{label:<14}{r['bytes_per_agent']:>10,} B/agent{r['ms_median']:>9.3f} ms "
                  f"[{r['ms_min']:.3f}-{r['ms_max']:.3f}]")


if __name__ == "__main__":
    main()
