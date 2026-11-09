# Update II execution plan (Nov 8 to Nov 18, 2026)

AI first draft (Claude), Nov 8, 2026, written from the Update II handoff and from my decisions in that chat.
Update II is due **Wed Nov 18, 11:59 PM**: slides PDF `Lnu_Gowda_update2.pdf`, code pushed, README and AI_USAGE.md updated, experiment scripts in the repo.

## How we work

- Claude does the tasks in order, tests each one on a copy of my data, and writes the files straight into my repo.
- After each phase, Claude gives one "run and commit" block. I run it on my Mac, compare the output, and make the commits myself.
- Claude stops and asks only when: a result contradicts this plan, a default decision below turns out wrong, or a step needs the raw trace or my Mac.
- Fixed rules (graded or penalized): I make every commit, with honest messages. AI_USAGE.md stays accurate. A code drill at the end of each phase. The paper text and the slide content are mine.

## Decisions

Defaults marked "default" can be changed by me at any time before the phase that uses them.

| # | Decision | Choice | Status |
|---|---|---|---|
| D1 | CPU-only jobs (72) | Keep dropped. Report count, share and hours; state the limitation (GPU-only model) | decided |
| D2 | How to make load and waiting realistic | B + C: report results only for jobs arriving in the busy weeks (Sep 25 to Nov 19, 2017; earlier weeks are warm-up), and add the trace's locality rule (a job with at most 8 GPUs must run on one machine). Shrinking the cluster only as a stress test | default |
| D3 | Hardware | MacBook Pro (Apple M5, 4 fast + 6 slow cores), Open MPI 5.0.11 + mpi4py | decided |
| D4 | Scope | Full plan. If the single-agent SOM does not run end to end by **Nov 13 evening**, switch to the cut version (see Risks) | decided |
| D5 | SOM input features | d = 3: log2(GPUs), log10(estimated runtime in s), log2(user's mean GPU count so far). Each scaled to [0, 1] with fixed bounds (no future data). Change from proposal: user and VC are not one-hot (one-hot users would make d about 340, so messages and BMU search would be about 100 times bigger); VC enters through which agent owns the job | default |
| D6 | Map size | 10 x 10 for RQ1 and RQ2. RQ3 sizes: 5x5, 10x10, 20x20, 40x40 | default |
| D7 | How cells own machines | Cells are ordered in a snake path over the grid (neighbouring cells stay next to each other). Machines are handed out along that path, in proportion to each cell's recent GPU-hour demand. Recomputed every exchange (single agent: every simulated hour). If the BMU's machines have no room, try the cells nearest on the grid | default |
| D8 | Ablations ("what is the SOM doing") | (a) 1 x 1 map = no SOM, same agents; (b) hand-made rule: machines split by job-size group (1, 2-4, 5-8, >8 GPUs). The SOM must beat (b) to show it learns something a simple rule doesn't | default |
| D9 | Exchange methods (RQ3) | Allgather of full maps (baseline), Allreduce (sum, then divide by k), Allgatherv of changed cells only | default |
| D10 | Hypothesis for refined RQ3 | **I write it.** Shape: "Sending only changed cells cuts bytes per exchange by at least X% after the map settles, with median JCT within Y% of full-map exchange." | open: mine |
| D11 | Values | τ = 10, 60, 300, 900, 3600 s; k = 2 to 5 (exchange benchmark up to 8); 10 seeds; report median and IQR (as in the proposal) | default |
| D12 | SJF | Queue ordered by estimated runtime, started from the front until a job doesn't fit (same "strict" rule as FIFO). Estimate = user's mean runtime of their jobs that already finished in the simulation; a new user gets the mean of all finished jobs so far | default |
| D13 | Random sampling (Sparrow-style) | Per job, probe 2 random machines; place on the probed machine with the most free GPUs if it fits; otherwise wait and retry at the next event. Seeded | default |
| D14 | Machine ownership between agents | At an exchange, only fully idle machines can change owner | default |
| D16 | Placement baselines | Least-loaded **and** best-fit (fullest machine that still has room). Added after Phase 1: with the locality rule, least-loaded spreads 1-GPU jobs over every machine, so 8-GPU jobs never find a free machine and strict FIFO stalls (busy-week mean wait 7.8 days). Best-fit gives 9.3% of jobs waiting. The SOM must beat best-fit, not only least-loaded | default |
| D17 | Cluster for RQ1/RQ2 | Two settings: the real log cluster (2,336 GPUs; optimistic) and a calibrated cluster at 93% (2,172 GPUs, same machine mix), where FIFO + locality + best-fit makes 33.7% of busy-week jobs wait over 10 min, matching the real cluster's 32.1%. Replaces the 60/75/90% load levels, which would give queues of weeks | default |
| D18 | Strict queue vs out-of-order starts | Open. Our strict queue makes fewer jobs wait than the real cluster, but much longer (p90 453 vs 93 min at 93%). Option: add a "backfill" queue (start a later job that fits when the front one doesn't). Decide before Phase 3 | open |
| D15 | Metrics | Median and p99 JCT, mean wait, % of jobs that waited, JCT and wait by size group, GPU utilization, makespan. All over busy-week jobs only. Exchange: bytes per agent per exchange, wall-clock ms per exchange (`MPI.Wtime`, exchange only) | default |

## Phases and tasks

### Phase 1: workload and realism (Sun Nov 8 to Mon Nov 9)

| Task | What | Files | Done when |
|---|---|---|---|
| 1.1 | MPI smoke test | `scripts/mpi_hello.py`, `requirements.txt` | 4 processes print `[0, 1, 2, 3]` (done) |
| 1.2 | Workload description | `scripts/workload.py`, `tests/test_workload.py` | 35 tests pass (done) |
| 1.3 | Save each job's first start time; count CPU-only jobs | `sim/trace.py`, `tests/test_trace.py` | I re-run trace.py; `jobs.csv` has `first_start` (done) |
| 1.4 | Real wait (first start minus submit) by size group and week | `scripts/workload.py`, tests | Real wait table printed (done) |
| 1.5 | Locality rule (D2-C) as an option | `sim/cluster.py`, `sim/simulator.py`, tests | Old tests still pass; new tests for the rule (done) |
| 1.6 | Busy-week metrics (D2-B), utilization, results by size group | `sim/simulator.py`, `sim/metrics.py`, tests | Summary can be limited to an arrival window (done) |
| 1.7 | Simulated vs real wait | `scripts/compare_waits.py` | Table: real vs simulated wait, locality off and on (done) |
| 1.8 | Workload figures | `scripts/figures_workload.py`, `requirements.txt` (matplotlib) | 4 PNGs in `results/figures/` (done) |
| 1.9 | Code drill (15 min) | none | Me: trace, cluster, workload |

### Phase 2: baselines (Tue Nov 10 to Wed Nov 11)

| Task | What | Files | Done when |
|---|---|---|---|
| 2.1 | Runtime estimator (D12), updated only when a job finishes, so no future data | `sim/estimator.py`, tests | Test shows a job never sees runtimes of jobs not yet finished (done) |
| 2.2 | Queue policies: FIFO, SJF | `sim/simulator.py`, tests | Hand-checked tiny traces (done) |
| 2.3 | Random-sampling placement (D13) | `sim/cluster.py` or `sim/placement.py`, tests | Same seed gives the same result (done) |
| 2.4 | Safety checks in every run: GPUs in use never above capacity; every job starts once and ends once | `sim/simulator.py` | Asserts on the full run (done) |
| 2.5 | Baseline runner (runs in parallel with multiprocessing) + cluster calibration | `scripts/run_baselines.py`, `scripts/calibrate_cluster.py`, `sim/machines.py` (shrink) | `results/baselines.csv`: 50 runs (done) |
| 2.6 | Code drill (15 min) | none | Me: estimator, queue policies |

### Phase 3: single-agent SOM (Thu Nov 12 to Fri Nov 13)

| Task | What | Files | Done when |
|---|---|---|---|
| 3.1 | SOM: features (D5), BMU search, update with decaying learning rate and neighbourhood | `sim/som.py`, tests | Tests: BMU on a known map; update moves the BMU most, neighbours less |
| 3.2 | Cells own machines (D7); placement on the BMU's machines, then nearest cells | `sim/som_placement.py`, tests | Tiny cluster example worked by hand |
| 3.3 | SOM scheduler in the simulator + ablations (D8) | `sim/simulator.py`, `scripts/run_baselines.py` | SOM, no-SOM, size-rule run on the full trace |
| 3.4 | Map figure: each cell coloured by mean GPU count and mean runtime of its jobs | `scripts/figures_som.py` | PNG |
| 3.5 | **Checkpoint Nov 13 evening:** SOM end to end? If not, switch to the cut version | none | Decision written in DESIGN.md |
| 3.6 | Code drill (15 min) | none | Me: BMU, update rule, cost m x n x d per job |

### Phase 4: multi-agent and MPI (Sat Nov 14 to Sun Nov 15)

| Task | What | Files | Done when |
|---|---|---|---|
| 4.1 | Agents: VCs grouped into k agents (DESIGN.md decision 3); each with its own queue, SOM and machines; runs in windows of τ simulated seconds | `sim/agents.py`, tests | k = 1 gives the same result as the single-agent SOM |
| 4.2 | Exchange step: test mode (one process, plain copy) and MPI mode (mpi4py), same code path; average maps; re-balance idle machines (D14) | `sim/exchange.py`, tests | Runs in both modes |
| 4.3 | Correctness: MPI run = test mode, identical start and end for every job, k = 2 to 5, 3 seeds | `scripts/check_mpi_equals_local.py` | Script prints "identical" for every case |
| 4.4 | Exchange benchmark (RQ3): 3 methods (D9) x map sizes x k = 2 to 8; 1 warm-up + 5 runs; bytes and ms per exchange | `scripts/bench_exchange.py` | `results/bench_exchange.csv` |
| 4.5 | Code drill (15 min) | none | Me: where agents wait (the exchange), what is sent, how big it is |

### Phase 5: experiments, figures, docs (Mon Nov 16)

| Task | What | Files | Done when |
|---|---|---|---|
| 5.1 | Sweeps: RQ1 (scheduler x k), RQ2 (τ at k = 5), 10 seeds; test mode for placement results, MPI for timing | `scripts/run_experiments.py` | `results/rq1.csv`, `results/rq2.csv` |
| 5.2 | All figures with labelled axes and units | `scripts/figures.py` | Figures 1-5 as PNG |
| 5.3 | README: how to run every experiment; one line per new file | `README.md` | Steps work from a fresh clone |
| 5.4 | AI_USAGE.md brought up to date, including the two corrections (README was AI-drafted; work mode changed Nov 8) | `AI_USAGE.md` | Matches the commit history |
| 5.5 | DESIGN.md: changes from the proposal (D2, D5, refined RQ3 + my H3) | `DESIGN.md` | Each change has its reason |

### Phase 6: slides and rehearsal (Tue Nov 17), submit (Wed Nov 18)

| Task | What | Done when |
|---|---|---|
| 6.1 | Slide outline: I decide the point of each slide; Claude helps with layout and cutting words | 5-6 slides, answers to every professor question |
| 6.2 | Full code drill (30 min), focus on the exchange and correctness | I can trace any file |
| 6.3 | Rehearse | Under 4:30 |
| 6.4 | Wed Nov 18: buffer, export PDF, push, submit | Before 11:59 PM |

## Experimental design (for the 30-point criterion)

| | RQ1: SOM agents vs baselines | RQ2: staleness | RQ3: coordination cost |
|---|---|---|---|
| Vary | Scheduler (FIFO and SJF queues; least-loaded, best-fit, random sampling, SOM agents, no-SOM, size rule); k = 2 to 5; cluster: real (2,336 GPUs) and calibrated (2,172 GPUs) | τ = 10, 60, 300, 900, 3600 s at k = 5 | Method (Allgather, Allreduce, changed cells); map 5x5 to 40x40; k = 2 to 8 |
| Fixed | τ = 60 s, 10 x 10 map, locality on | 10 x 10 map | d = 3 |
| Measure | D15 (simulated time) | Same | Bytes per agent per exchange; ms per exchange (wall clock); median JCT |
| Trials | 10 seeds; median + IQR | Same | 1 warm-up + 5 runs; median + spread |
| Robustness | list and max clusters; locality off | | |

Two kinds of time: simulated time (JCT, wait, from the trace's clock) and wall-clock time (only the MPI exchange, measured with `MPI.Wtime`). Laptop MPI goes through shared memory, not a network, so bytes are the main RQ3 number and timings are a lower bound.

## Changes after Phase 1 (Nov 8)

- Load is not 42%: weeks Sep 25 to Nov 19 run at 68-85% average load; the first 6 weeks are almost empty. So D2 uses the busy weeks, and shrinking the cluster is only a stress test.
- Simulated FIFO on the log cluster, busy weeks: no locality 6.7% of jobs wait; locality + least-loaded 100% wait (mean 7.8 days); locality + best-fit 9.3% wait. Placement choice dominates once locality is on, which is where the SOM can matter. Added D16.
- Real wait comparison waits on my re-run of `sim.trace` (adds `first_start`).

## Changes after Phase 2 (Nov 8)

- Real wait (from `first_start`), busy weeks: 32.1% of jobs wait over 10 min, median 2.7 min, p90 93 min, similar across job sizes. Our full-size simulator with FIFO + locality + best-fit: 7.6%, median 0. The simulator is optimistic: it has no team quotas and no start-up delay. Added D17 (calibrated cluster).
- Baselines, busy weeks, mean wait (min), real / 93% cluster: FIFO+best-fit 9.7 / 112.7; SJF+best-fit 2.2 / 13.7; FIFO+least-loaded 11,214 / 13,633; random sampling (median of 10 seeds) FIFO 7,503 / 11,816, SJF 1,091 / 1,678. Spreading placements (least-loaded, random) fragment machines and block multi-GPU jobs; best-fit is the baseline to beat.
- CPU-only work left out: 72 dropped jobs (3.6 h) + 506 kept jobs' CPU-only attempts (80.5 h), about 84 h against 3,237,307 GPU-hours (0.003%).

## Risks and backup

| Risk | Backup |
|---|---|
| Multi-agent MPI not working by Nov 15 | Agents in test mode only (keeps RQ1 and RQ2) + the stand-alone exchange benchmark (keeps RQ3) |
| SOM not end to end by Nov 13 | Cut version: baselines + no-SOM agents + exchange benchmark; SOM shown as design + unit-tested map |
| Averaging maps from different agents scrambles them | Same starting map (same seed) for all agents, frequent exchange; measure map error; report if it fails |
| SOM does not beat the size rule | Still answers RQ1 (as the proposal's risk section says); report it |
| Timings noisy (slow cores, no core pinning on macOS) | Repeat runs, report median and spread, close other apps |
