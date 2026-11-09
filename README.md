# Decentralized Placement of Deep Learning Training Jobs Using Self-Organizing Maps

DSCI-650 course project, Rochester Institute of Technology.
Author: Thejas Nagesh Gowda (individual project).

## What this project is

Independent scheduling agents, each with a self-organizing map (SOM),
place deep-learning training jobs on a simulated GPU cluster. Agents
share fixed-size map summaries instead of full cluster state. A
trace-driven simulator replays Microsoft's Philly trace to compare this
with centralized baselines (FIFO, shortest-job-first, least-loaded) and
Sparrow-style random sampling. Metrics: job completion time, makespan,
GPU utilization and coordination cost.

## Requirements

- Python 3 (tested with 3.14.2)
- Packages in `requirements.txt` (numpy, pandas, pytest, matplotlib, mpi4py)
- Open MPI (tested with 5.0.11), needed by mpi4py

## Data

- Microsoft Philly trace: `trace-data.tar.gz` from
  https://github.com/msr-fiddle/philly-traces (license CC-BY-4.0;
  cite Jeon et al., USENIX ATC 2019).
- Extract it to `~/philly-traces/trace-data`. It is not stored in this repo.

## How to build and run

Run all commands from the repository root.

1. Set up once:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the tests:
   ```bash
   python3 -m pytest
   ```
3. Clean the trace into `data/jobs.csv`:
   ```bash
   python3 -m sim.trace ~/philly-traces/trace-data/cluster_job_log data/jobs.csv
   ```
   It prints how many jobs were kept and dropped. Expected: 117,325 jobs
   in the log, 111,856 kept.
4. Compare the two runtime definitions:
   ```bash
   python3 scripts/compare_runtimes.py data/jobs.csv
   ```
5. Build the three cluster options (`data/machines_list.csv`,
   `data/machines_log.csv`, `data/machines_max.csv`):
   ```bash
   python3 -m sim.machines ~/philly-traces/trace-data data
   ```
   Expected: list 2,490 GPUs, log 2,336 GPUs, max 3,918 GPUs.
6. Run strict FIFO with least-loaded placement on each cluster option:
   ```bash
   python3 -m sim.simulator data/jobs.csv data/machines_list.csv data/results_fifo_list.csv
   python3 -m sim.simulator data/jobs.csv data/machines_log.csv data/results_fifo_log.csv
   python3 -m sim.simulator data/jobs.csv data/machines_max.csv data/results_fifo_max.csv
   ```
   Each prints median and p99 job completion time, mean wait, the share
   of jobs that waited and makespan, first for all jobs, then for jobs
   arriving in the busy weeks only (Sep 25 to Nov 19, 2017), with GPU
   utilization. Options: `--locality` (a job that fits on one machine must
   run on one machine); `--fit best_fit` (pack small jobs onto the fullest
   machine that has room) or `--fit random --seed N` (Sparrow-style: probe 2
   random machines), default `least_loaded`; `--queue sjf` (shortest
   estimated runtime first, from the user's finished jobs), default `fifo`.
7. Describe the workload (arrival rate, burstiness, job sizes, runtimes,
   load on each cluster option, load by week, and the real cluster's wait):
   ```bash
   python3 -m scripts.workload data/jobs.csv data/machines_log.csv data/machines_list.csv data/machines_max.csv
   ```
8. Compare simulated waits with the real Philly cluster's waits, by job size:
   ```bash
   python3 -m scripts.compare_waits data/jobs.csv data/machines_log.csv
   ```
9. Draw the workload figures into `results/figures/`:
   ```bash
   python3 -m scripts.figures_workload data/jobs.csv data/machines_log.csv
   ```
10. Check the MPI install (4 processes, one Allgather):
    ```bash
    mpirun -n 4 python3 scripts/mpi_hello.py
    ```
11. Find the cluster size where simulated waits match the real cluster's
    (writes `data/machines_log_<percent>.csv`):
    ```bash
    python3 -m scripts.calibrate_cluster data/jobs.csv data/machines_log.csv
    ```
12. Run every baseline scheduler (FIFO and SJF; least-loaded, best-fit and
    random sampling with 10 seeds) on the real and calibrated clusters, in
    parallel; writes `results/baselines.csv`:
    ```bash
    python3 -m scripts.run_baselines data/jobs.csv data/machines_log.csv data/machines_log_93.csv
    ```

## Data decisions

| Decision | Choice | Why |
|---|---|---|
| Jobs dropped | 5,236 never started; 233 had no usable attempt (161 missing a time, 72 no GPU). 111,856 kept, including Failed and Killed jobs. | Dropped jobs can't be replayed. Failed and Killed jobs still used GPUs. |
| Runtime | `runtime_gpu`: attempt durations added up. `runtime_span` stays in the CSV for comparison only. | Gaps between retries were the real scheduler's waiting, and the GPUs were free then. The span adds 4.4% GPU-hours and holds GPUs during gaps of up to 27 days. |
| GPU count | Largest GPU count of any usable attempt | Attempts run one after another, so a job never holds more than its largest attempt. |
| Known issue | 4 attempts end before they start, all on Nov 5, 2017, around 1:30 AM | Likely the daylight-saving clock change. Those attempts are ignored. |
| Cluster | `log` is the main option: 415 machines, 2,336 GPUs, each machine's size taken from the GPUs jobs actually used. `list` and `max` are run as robustness checks. | The machine list contradicts the job log for 410 of the 415 machines that ran jobs; on 238 of them, jobs used more GPUs than the list says exist. Under FIFO, `log` also has the most waiting (5.4% of jobs, vs 1.4% for `list` and 0% for `max`), so differences between schedulers show most there. |
| Placement (least-loaded) | Machines with the most free GPUs first, until the job has enough. A job is split across machines only when no single machine has room. | In the trace, 96.5% of attempts with 8 or fewer GPUs ran on one machine, and about 40% of larger ones were split over partly free machines. Limitation: a split job does not run slower in the simulator. |

## Code layout

| Path | What it is |
|---|---|
| `README.md` | This file |
| `AI_USAGE.md` | How AI was used and how I checked it |
| `DESIGN.md` | Multi-agent design decisions, changes from the proposal, items to revisit |
| `requirements.txt` | Python packages |
| `sim/trace.py` | Reads the raw Philly job log, drops jobs that can't be replayed, writes one clean row per job |
| `tests/test_trace.py` | Tests for `sim/trace.py` on small hand-made jobs |
| `scripts/compare_runtimes.py` | Compares the two runtime definitions in `data/jobs.csv` |
| `sim/machines.py` | Builds the three cluster options (which machines, how many GPUs each) |
| `tests/test_machines.py` | Tests for `sim/machines.py` on small made-up machines |
| `sim/cluster.py` | Free GPUs per machine during a simulation; places jobs and releases them |
| `tests/test_cluster.py` | Tests for `sim/cluster.py` on tiny made-up clusters |
| `sim/simulator.py` | Event-driven simulator: replays jobs with a strict FIFO queue and writes per-job results |
| `tests/test_simulator.py` | Tests for `sim/simulator.py` on tiny made-up traces, checked by hand |
| `sim/metrics.py` | JCT, wait by job size, GPU utilization, and the busy-weeks window, shared by all scripts |
| `tests/test_metrics.py` | Tests for `sim/metrics.py`, checked by hand |
| `scripts/workload.py` | Describes the workload: arrivals, burstiness, job sizes, runtimes, load by cluster option and by week, real waits |
| `tests/test_workload.py` | Tests for `scripts/workload.py`, checked by hand |
| `scripts/compare_waits.py` | Simulated vs real waits by job size, with and without the locality rule |
| `scripts/figures_workload.py` | Draws the four workload figures |
| `sim/estimator.py` | Runtime estimate for SJF: the user's mean runtime of jobs that already finished |
| `tests/test_estimator.py` | Tests for `sim/estimator.py` |
| `scripts/calibrate_cluster.py` | Shrinks the cluster step by step and compares simulated waits with real ones |
| `scripts/run_baselines.py` | Runs all baseline schedulers in parallel and writes one row per run |
| `tests/test_runners.py` | Tests for `scripts/run_baselines.py` on a tiny trace |
| `scripts/mpi_hello.py` | MPI install check: each process prints its rank, then one Allgather |
| `ai_planning/` | AI-drafted plans, with my decisions |
