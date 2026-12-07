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
| D7 | How cells own machines | As built (changed from the first draft's "snake path"): cells ordered by their typical job's GPUs, then runtime; machines ordered by size; each cell gets machines in proportion to its recent demand (GPUs x estimated runtime, halved every hour), so cells of big jobs get big machines. Re-divided every simulated hour. A job takes the fullest machine with room among its cell's machines, then the nearest cells' on the grid | default |
| D8 | Ablations ("what is the SOM doing") | (a) 1 x 1 map = no SOM, same agents; (b) hand-made rule: machines split by job-size group (1, 2-4, 5-8, >8 GPUs). The SOM must beat (b) to show it learns something a simple rule doesn't | default |
| D9 | Exchange methods (RQ3) | Allgather of full maps (baseline), Allreduce (sum, then divide by k), Allgatherv of changed cells only | default |
| D10 | Hypothesis for refined RQ3 | **I write it.** Shape: "Sending only changed cells cuts bytes per exchange by at least X% after the map settles, with median JCT within Y% of full-map exchange." | open: mine |
| D11 | Values | τ = 10, 60, 300, 900, 3600 s; k = 2 to 5 (exchange benchmark up to 8); 10 seeds; report median and IQR (as in the proposal) | default |
| D12 | SJF | Queue ordered by estimated runtime, started from the front until a job doesn't fit (same "strict" rule as FIFO). Estimate = user's mean runtime of their jobs that already finished in the simulation; a new user gets the mean of all finished jobs so far | default |
| D13 | Random sampling (Sparrow-style) | Per job, probe 2 random machines; place on the probed machine with the most free GPUs if it fits; otherwise wait and retry at the next event. Seeded | default |
| D14 | Machine ownership between agents | At an exchange, only fully idle machines can change owner | default |
| D16 | Placement baselines | Least-loaded **and** best-fit (fullest machine that still has room). Added after Phase 1: with the locality rule, least-loaded spreads 1-GPU jobs over every machine, so 8-GPU jobs never find a free machine and strict FIFO stalls (busy-week mean wait 7.8 days). Best-fit gives 9.3% of jobs waiting. The SOM must beat best-fit, not only least-loaded | default |
| D17 | Cluster for RQ1/RQ2 | Two settings: the real log cluster (2,336 GPUs; optimistic) and a calibrated cluster at 93% (2,172 GPUs, same machine mix), where FIFO + locality + best-fit makes 33.7% of busy-week jobs wait over 10 min, matching the real cluster's 32.1%. Replaces the 60/75/90% load levels, which would give queues of weeks | default |
| D18 | Strict queue vs out-of-order starts | Added `fifo_backfill` as an extra queue (later jobs among the first 64 may start when the front one doesn't fit); strict FIFO stays the default and the calibration (D17) uses strict FIFO. Taken by Claude as the recommended default when I did not answer; reversible | default |
| D19 | The SOM's role (checkpoint, Nov 8) | Both, as a 2 x 2 (my choice: "try both"): inside each agent, best-fit or SOM cells; between agents, machines re-divided by one demand number or by the SOM summary (8-GPU machines first to agents whose map shows big jobs). The no-SOM design is best-fit + one number | decided |
| D20 | Agent GPU budget (Phase 4) | Each agent's share of GPUs follows its current need: GPUs it uses + GPUs its waiting jobs ask for. The first version used recent arrivals (halved every hour), which ignored jobs still waiting; on the 93% cluster, SJF, k = 5, tau = 60 it gave 209 (one number) and 105 (SOM summary) min mean wait, against 166 and 88 with "need". Changed for all designs; both recorded here | decided |
| D21 | Seeds for agent runs | 3 seeds per design for Update II (10 for the final paper). The seed sets the map's random start and each agent's starting machines. Checked on RQ2: designs without a SOM give the same result for almost every seed (same-size machines are interchangeable); of 15 one-number runs, only seed 2 at tau = 300 (+6%) and tau = 900 (+0.1%) differed, so they have almost no spread to report. Option for the final paper: also jitter arrival times a little per seed, for every scheduler, to measure how sensitive results are | default |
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
| 3.1 | SOM: features (D5), BMU search, update with decaying learning rate and neighbourhood | `sim/som.py`, tests | Tests: BMU on a known map; update moves the BMU most, neighbours less (done) |
| 3.2 | Cells own machines (D7); placement on the BMU's machines, then nearest cells | `sim/som_placement.py`, tests | Tiny cluster example worked by hand (done) |
| 3.3 | SOM scheduler in the simulator + ablations (D8) | `sim/simulator.py`, `scripts/run_baselines.py` | SOM, no-SOM (1 x 1 map = best-fit, tested), size-rule run on the full trace (done) |
| 3.4 | Map figure + map-size sweep | `scripts/figures_som.py` | 2 PNGs (done) |
| 3.5 | **Checkpoint:** SOM end to end? | none | Yes, on Nov 8: scope A stays. The SOM's role (D19) is open |
| 3.6 | Code drill (15 min) | none | Me: BMU, update rule, cost m x n x d per job |

### Phase 4: multi-agent and MPI (Sat Nov 14 to Sun Nov 15)

| Task | What | Files | Done when |
|---|---|---|---|
| 4.1 | Agents: VCs grouped into k agents (DESIGN.md decision 3); each with its own queue, map and machines; runs in windows of τ simulated seconds | `sim/agents.py`, tests | k = 1 gives exactly the single-agent result, best-fit and SOM (done, test) |
| 4.2 | Exchange step: one-process mode and MPI mode, same Agent code; average maps; re-divide idle machines (D14) | `sim/agents.py` (both modes in one file), tests | Runs in both modes (done) |
| 4.3 | Correctness: MPI run = one-process run, identical start and end for every job | `scripts/check_mpi_equals_local.py` | Identical for k = 2, 3, 4, all 4 designs (done, on a job subset; full run on my Mac) |
| 4.4 | Exchange benchmark (RQ3): 3 methods (D9) x map sizes x k = 2 to 8; 1 warm-up + 5 runs; bytes and ms per exchange | `scripts/bench_exchange.py` | Script works (k = 2 here); real numbers from my Mac |
| 4.4b | Experiment runner for RQ1 (k = 2-5) and RQ2 (τ), 3 seeds | `scripts/run_agents.py` | RQ2 run here; RQ1 on my Mac |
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

## Changes after Phase 3 (Nov 8)

- The SOM runs end to end (checkpoint met). A 1 x 1 map reproduces best-fit job for job (test), so any difference comes from the learned groups.
- Single agent, busy weeks, mean wait in minutes (SOM: median of 10 seeds), full / 93% cluster: FIFO best-fit 9.7 / 112.7, size rule 8.7 / 117.9, SOM 20.2 / 163.1; SJF best-fit 2.2 / 13.7, size rule 2.3 / 13.3, SOM 3.4 / 20.9; FIFO + backfill best-fit 1.7 / 9.7, size rule 1.7 / 9.5, SOM 1.9 / 12.4. The SOM placement loses to best-fit everywhere; 5-8 GPU jobs suffer most.
- Map size (93% cluster, median of 3 seeds), FIFO mean wait: 1 x 1 = 112.7, 2 x 2 = 124.1, 3 x 3 = 128.2, 5 x 5 = 152.8, 10 x 10 = 165.1 min; SJF 13.7 to 21.0. More cells = smaller machine groups = less room to pack.
- What the map learned (figure 5): one corner holds multi-GPU long jobs, most of the map holds 1-GPU jobs split by runtime. It does group similar jobs; the grouping just does not pay off in placement here.
- H1 (median JCT within 15% of the best centralized baseline) passes for the single-agent SOM with SJF (+0.4% full, +1.5% at 93%) even though mean wait and 5-8 GPU jobs are clearly worse. Median JCT mostly measures small short jobs, so H1 alone would hide this; report wait by size group next to it.
- Backfill (D18) cuts waiting a lot: 93% cluster, best-fit mean wait 112.7 (strict FIFO) to 9.7 min.
- Exploratory, not adopted: a "pack partly used machines first" variant made the SOM worse (FIFO 93%: 246.7 min).

## Changes after Phase 4 (Nov 8, first results)

- One agent reproduces the single scheduler exactly; MPI agents reproduce one-process agents exactly (k = 2, 3, 4; all 4 designs).
- 5 agents, 93% cluster, tau = 60 s, "need" budget (D20): every agent design is far behind one central scheduler (central SJF + best-fit: 13.7 min mean wait; best agent design: about 88 min). Reason: each agent sees only its own machines, and a machine moves only when fully idle.
- The SOM summary helps the agents: SJF, best-fit inside: 166 (one number) vs 88 min (SOM summary); FIFO: 294 vs 228. SOM cells inside an agent stay worse than best-fit inside, as in Phase 3.
- H1 fails at k = 5 on the 93% cluster: best agent median JCT about 40 min vs 27.7 central (+45%). RQ1 on the full cluster and k = 2-4 is still to run.
- Summary size per exchange, from one other agent: 3,280 B with a 10 x 10 map (300 weights + 100 demands + 10 numbers), 88 B with one number. It depends on the map, not on the number of machines (test).

- RQ2 (93% cluster, k = 5, SJF, best-fit inside, 3 seeds), mean wait in minutes, median [min-max]: SOM summary tau = 10: 98.0 [81.8-106.3], 60: 88.0 [81.4-97.4], 300: 89.6 [79.4-90.4], 900: 88.0 [81.2-102.8], 3600: 102.3 [97.6-114.8]. One number: 107.3, 188.9, 124.9 [124.9-132.4], 104.1 [104.1-104.2], 110.3 (almost no spread, see D21). The SOM summary beats one number at every tau. Staleness barely matters up to 15 min; the seed spread is bigger than the tau effect until 1 hour. The one-number design jumps with no pattern, so a single run of it is fragile.
- Exchange size with k = 5: 13.1 KB per agent per exchange (SOM summary, 10 x 10) vs 0.35 KB (one number).

## Results from my Mac (Nov 15): RQ1 and RQ3

RQ1 (k = 2-5, tau = 60 s, 3 seeds; best-fit inside each agent). Median JCT vs the best central scheduler (SJF + best-fit), SOM summary / one number:
- Full cluster, SJF: k = 2: +5% / +5%; k = 3: +8% / +7%; k = 4: +13% / +12%; k = 5: +16% / +26%.
- 93% cluster, SJF: k = 2: +14% / +16%; k = 3: +21% / +21%; k = 4: +34% / +33%; k = 5: +43% / +55%.
- H1 (within 15%, up to 5 agents): holds on the full cluster up to 4 agents; fails at 5 agents and on the busier 93% cluster from 3 agents. The gap grows with the number of agents and with load.
- Mean wait shows a bigger gap than median JCT (full cluster, SJF, k = 4: 16.6 min with SOM summary vs 2.2 min central), and 5-8 GPU jobs suffer most.
- SOM summary vs one number (mean wait): with 4-5 agents the SOM summary is better in 7 of 8 cases, by 28-53%; worse in 1 (full cluster, FIFO, k = 4: +16%). With 2 agents it is equal or worse in 3 of 4. Correction: the Nov 8 claim that it "halves" the wait holds only for the best case (93%, SJF, k = 5: 88 vs 189 min).
- SOM cells inside an agent are worse than best-fit inside in nearly every case.

RQ3 (exchange benchmark, Apple M5, Open MPI 5.0.11; median of 5 runs x 200 exchanges; spread at most 10%):
- Bytes each agent receives per exchange, 10 x 10 map: Allgather 2.4 KB x (k - 1), so 16.8 KB at k = 8; Allreduce 2.4 KB at every k; changed cells at 5%: 0.2-1.1 KB.
- Time per exchange, 10 x 10 map: 0.002-0.015 ms; 40 x 40 map: up to 0.066 ms (Allgather, k = 7). Times jump at k = 5, when processes no longer fit on the 4 fast cores.
- Measured in the RQ1 runs: about 4.8% of map cells change between exchanges at tau = 60 s (range 4.6-5.1%), so sending only changed cells would cut map bytes by about 94%.
- Over the whole trace (k = 5, about 68,000 exchanges) the exchange takes under 1 s of compute in total; bytes are tiny next to a network's bandwidth. On a laptop, the cost that matters is agents waiting for each other at the exchange, not the data.
- Not measured yet: how much placement quality "changed cells only" would cost (the agents always send full maps). The refined RQ3 has no hypothesis set before these numbers (D10).

## Status Dec 7

- Update II was cancelled; the final paper and presentation are due Dec 14.
- The professor's answer on next directions (A: size histogram vs SOM summary, B: agents passing jobs or idle GPUs, C: perfect-runtime upper bound, D: Helios trace with team quotas): "try all of them and see where they go". Plan: A before Dec 14 if time allows; the rest are future work in the paper and the capstone over winter.
- Dec 7: AI_USAGE.md and DESIGN.md brought up to date (AI-drafted, checked by me).
- Dec 7, MPI check on the full trace with 5 agents (my Mac): MPI and one-process schedules identical in all four designs. In these runs the exchange took 88-93% of the run time (0.25 ms per exchange with one demand number, 352 B per agent; 0.32 ms with the SOM summary, 13,120 B per agent): 37 times more bytes cost only 30% more time. The bare Allgather in the benchmark takes about 0.012 ms at k = 5, so the exchange time is mostly agents waiting for the busiest agent and computing the re-division, not moving data. The timer covers both; splitting them needs finer timing (future work).
- Dec 7: README results summary (drafted in another Claude chat) corrected to use medians over seeds, matching the figures: +34% (not +31%), 16.6 / 78.6 min (not 19.6 / 80.3), 165.1 min (not 160.8), 28-53% (not 26-53%).

## Risks and backup

| Risk | Backup |
|---|---|
| Multi-agent MPI not working by Nov 15 | Agents in test mode only (keeps RQ1 and RQ2) + the stand-alone exchange benchmark (keeps RQ3) |
| SOM not end to end by Nov 13 | Cut version: baselines + no-SOM agents + exchange benchmark; SOM shown as design + unit-tested map |
| Averaging maps from different agents scrambles them | Same starting map (same seed) for all agents, frequent exchange; measure map error; report if it fails |
| SOM does not beat the size rule | Still answers RQ1 (as the proposal's risk section says); report it |
| Timings noisy (slow cores, no core pinning on macOS) | Repeat runs, report median and spread, close other apps |
