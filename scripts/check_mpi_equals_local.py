"""Correctness check: k agents as k MPI processes give exactly the same schedule as one process.

Every process runs one agent (sim/agents.py run_mpi). Rank 0 then runs the
same k agents in one process (run_local) and compares the start and end time
of every job. It also reports what the exchange cost: messages, bytes and
wall-clock time spent in the exchange (MPI.Wtime, exchange only).

Run from the repository root, for example with 5 agents:
    mpirun -n 5 python3 -m scripts.check_mpi_equals_local data/jobs.csv data/machines_log_93.csv
Options: --tau 60, --queue fifo|sjf|fifo_backfill, --limit N (first N jobs only, faster)
"""

import argparse
import time

from mpi4py import MPI

from sim.agents import INSIDE, SHARE, run_local, run_mpi
from sim.machines import load_machines
from sim.simulator import load_jobs_csv


def main():
    parser = argparse.ArgumentParser(description="Check MPI agents against one-process agents.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", help="cluster, e.g. data/machines_log_93.csv")
    parser.add_argument("--tau", type=float, default=60, help="seconds of simulated time between exchanges")
    parser.add_argument("--queue", default="fifo", choices=("fifo", "sjf", "fifo_backfill"))
    parser.add_argument("--limit", type=int, default=0, help="use only the first N jobs (0 = all)")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    k, rank = comm.Get_size(), comm.Get_rank()
    jobs = load_jobs_csv(args.jobs)
    if args.limit:
        jobs = jobs[: args.limit]
    machines = load_machines(args.machines)
    if rank == 0:
        print(f"{k} agents (MPI processes), {len(jobs):,} jobs, tau = {args.tau:g} s, queue {args.queue}")

    all_same = True
    for inside in INSIDE:
        for share in SHARE:
            comm.Barrier()
            began = time.perf_counter()
            mpi_results, stats = run_mpi(comm, jobs, machines, tau=args.tau, inside=inside, share=share,
                                         queue=args.queue)
            seconds = time.perf_counter() - began
            if rank != 0:
                continue
            local_results, _ = run_local(jobs, machines, k=k, tau=args.tau, inside=inside, share=share,
                                         queue=args.queue)
            same = mpi_results == local_results
            all_same &= same
            per = stats["exchanges"]
            print(f"  inside={inside:<8} share={share:<6} "
                  f"{'identical' if same else 'DIFFERENT'}  |  exchanges {per:,}, "
                  f"summary {stats['summary_bytes'] / per:,.0f} B/agent/exchange, "
                  f"exchange time {stats['exchange_seconds'] / per * 1e3:.3f} ms/exchange "
                  f"({stats['exchange_seconds']:.1f} of {seconds:.1f} s)", flush=True)
            if not same:
                first = next(i for i, (a, b) in enumerate(zip(mpi_results, local_results)) if a != b)
                print(f"    first difference, job {first}: MPI {mpi_results[first]} vs local {local_results[first]}")
    if rank == 0:
        print("ALL IDENTICAL" if all_same else "SOME RUNS DIFFER")


if __name__ == "__main__":
    main()
