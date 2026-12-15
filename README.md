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

## Results so far (December 2026; may change after the final presentation)

All numbers are for the busiest weeks of the trace (Sep 25 to Nov 19, 2017; 88,978 jobs).
"7% smaller" is a 2,172-GPU cluster, sized so its waits match the real cluster's.
Results with randomness (agents, SOM) are the median of 3 seeds, as in the figures.

| | Full-size cluster (2,336 GPUs) | 7% smaller cluster |
|---|---|---|
| Best central scheduler (shortest job first + best-fit): mean wait | 2.2 min | 13.7 min |
| First in, first out + best-fit: mean wait | 9.7 min | 112.7 min |
| 4 agents sharing SOM summaries (shortest job first, best-fit inside each agent): median job completion time vs central | +13% | +34% |
| 4 agents sharing SOM summaries: mean wait | 16.6 min | 78.6 min |

- A SOM placer on its own did not beat best-fit (first in, first out: 112.7 min mean wait with a 1x1 map, up to 165.1 min with 10x10).
- With 4 to 5 agents, sharing the SOM summary instead of one demand number cut mean wait in 7 of 8 settings, by 28 to 53% (not with 2 agents).
- A plain job-size count (4 numbers, 112 B per agent) instead of the SOM summary (3,280 B) cut mean wait in 8 of 8 of those settings, by 16 to 54%: close to the SOM summary, so what helps is knowing job sizes, not the map (step 18).
- `scripts/check_mpi_equals_local.py` with 5 MPI processes gives exactly the same schedule as one process in all four setups, on the full trace.
- In those MPI runs the exchange takes about 90% of the run time (0.25-0.34 ms per exchange), while bytes barely matter: 352 B vs 13,120 B per agent per exchange costs only 30% more time. The time goes to agents waiting for the busiest one and to re-dividing machines, not to moving data.
- Exchange benchmark (10x10 map, one laptop): with Allgather the bytes grow with the number of agents. Sending only the changed cells (5% changed) cuts bytes by 93% but is slower, because it needs two MPI calls instead of one.

Result files are written to `results/` (not committed); steps 12 to 18 below recreate them.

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
   machine that has room), `--fit random --seed N` (Sparrow-style: probe 2
   random machines), `--fit som --seed N --som-size 10` (a self-organizing
   map groups similar jobs and each map cell owns machines) or
   `--fit size_rule` (the same with 4 fixed size groups), default
   `least_loaded`; `--queue sjf` (shortest estimated runtime first, from the
   user's finished jobs) or `--queue fifo_backfill` (later jobs that fit may
   start when the front one doesn't), default `fifo`.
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
12. Run every single-agent scheduler (FIFO, SJF and FIFO with backfill;
    least-loaded, best-fit, random sampling, SOM and the size rule, with 10
    seeds where there is randomness) on the real and calibrated clusters,
    in parallel (118 runs, a few minutes); writes `results/baselines.csv`:
    ```bash
    python3 -m scripts.run_baselines data/jobs.csv data/machines_log.csv data/machines_log_93.csv
    ```
13. Draw the SOM figures (what the trained map holds; wait vs map size) and
    write `results/som_size_sweep.csv`:
    ```bash
    python3 -m scripts.figures_som data/jobs.csv data/machines_log_93.csv
    ```
14. Check that k agents as k MPI processes give exactly the same schedule as
    the same agents in one process (prints "ALL IDENTICAL"), with the cost of
    the exchange (bytes and milliseconds per exchange):
    ```bash
    mpirun -n 5 python3 -m scripts.check_mpi_equals_local data/jobs.csv data/machines_log_93.csv
    ```
15. Multi-agent experiments (one-process mode, in parallel): RQ1 varies the
    number of agents, RQ2 the time between exchanges; writes
    `results/agents_rq1.csv` and `results/agents_rq2.csv`:
    ```bash
    python3 -m scripts.run_agents rq1 data/jobs.csv data/machines_log.csv data/machines_log_93.csv
    python3 -m scripts.run_agents rq2 data/jobs.csv data/machines_log_93.csv
    ```
16. Exchange cost benchmark (RQ3), once per number of agents; rows are added
    to `results/bench_exchange.csv`:
    ```bash
    for k in 2 3 4 5 6 7 8; do mpirun -n $k python3 -m scripts.bench_exchange; done
    ```
17. Draw the RQ1-RQ3 figures from the result files (a figure is skipped if
    its file is missing):
    ```bash
    python3 -m scripts.figures_rq
    ```
18. Experiment A: replace the SOM summary with a plain job-size count (the
    agent's recent work in 4 size groups: 1, 2-4, 5-8 and over 8 GPUs), with
    best-fit inside each agent; writes `results/agents_hist.csv`, then prints
    one number vs SOM summary vs size count side by side (needs step 15 first):
    ```bash
    python3 -m scripts.run_agents rq1 data/jobs.csv data/machines_log.csv data/machines_log_93.csv --inside best_fit --share hist --out results/agents_hist.csv
    python3 -m scripts.compare_summaries results/agents_rq1.csv results/agents_hist.csv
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
| `sim/som.py` | Self-organizing map: best-matching unit, update with shrinking rate and neighbourhood |
| `sim/som_placement.py` | SOM placer (map cells own machines by demand) and the size-rule ablation |
| `tests/test_som.py` | Tests for the SOM and the placers, checked by hand |
| `scripts/figures_som.py` | Figures: what the trained map holds, and wait vs map size |
| `sim/agents.py` | Multi-agent scheduling: agents, windows, the exchange, machine re-division; one-process and MPI modes |
| `tests/test_agents.py` | Tests for `sim/agents.py`, including "one agent = the single scheduler" |
| `scripts/check_mpi_equals_local.py` | Correctness: MPI agents give the same schedule as one-process agents |
| `scripts/run_agents.py` | Runs the RQ1 and RQ2 multi-agent experiments in parallel; `--inside` and `--share` pick designs (experiment A) |
| `scripts/compare_summaries.py` | Experiment A: mean wait with one number vs SOM summary vs size count |
| `scripts/bench_exchange.py` | RQ3: bytes and time of one map exchange by method, map size and number of agents |
| `scripts/figures_rq.py` | Figures for RQ1 (agents vs central), RQ2 (time between exchanges) and RQ3 (exchange cost) |
| `scripts/mpi_hello.py` | MPI install check: each process prints its rank, then one Allgather |
| `ai_planning/` | AI-drafted plans, with my decisions |
