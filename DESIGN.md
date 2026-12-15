# Design

Decisions for the scheduler and the experiments, with reasons, and items to revisit.
Built so far: the single-scheduler simulator (FIFO, SJF and backfill queues; least-loaded,
best-fit, random-sampling, SOM and size-rule placement) and the multi-agent scheduler
(one-process and MPI modes). Numbered decisions D1-D21 and all results are in
`ai_planning/2026-11-08-update2-plan.md`.

## Changes from the proposal

| Change | Reason |
|---|---|
| RQ3 refined: "How much coordination traffic do cheaper exchange methods (such as sending only updated cells) save compared with full-map exchange, and how much placement quality do they cost?" | Full-map all-to-all transfer and averaging is naive; a more efficient transfer is worth examining. As first written, H3 was true by definition (a full map always has m x n x d values). |
| The refined RQ3 has no hypothesis set before the results; it is reported as a measurement. Its second half (placement quality lost) is not measured yet | No hypothesis was written before the benchmark ran; writing one afterwards would not be a real test |
| 111,856 jobs, not 111,751 | Counted by our own parser (see README, Data decisions). |
| Agents are groups of VCs, not one VC each | Needed for RQ1's 2 to 5 agents and to cover the 10 smaller VCs (decision 3). |
| Locality rule: a job with at most 8 GPUs must run on one machine (D2) | In the trace, 96.5% of such attempts ran on one machine. Without the rule any job can be split for free, so no placement rule can do better than another |
| Results are measured on jobs arriving Sep 25 to Nov 19, 2017 (the busy weeks); earlier jobs are still simulated as warm-up (D2) | The first 6 weeks are almost empty. The trace average (42% load) hid that the busy weeks run at 68-85% |
| Load levels: instead of 60/75/90% load, a second cluster with 93% of the machines (same mix of sizes) (D17) | On the full cluster our simulator makes 7.6% of jobs wait over 10 min, against 32.1% on the real cluster. At 93% it is 33.7%. Shrinking to 60-90% load would give queues of weeks |
| Baselines: best-fit added next to least-loaded (D16); random sampling probes 2 machines per job (D13) | With the locality rule, least-loaded spreads small jobs over every machine and blocks big jobs; best-fit is the strong baseline |
| SOM input: 3 numbers (log2 GPUs, log10 estimated runtime, log2 user's mean GPUs), not one-hot user and VC (D5) | One-hot users would make d about 340, so messages and the best-matching-unit search would be about 100 times bigger. The VC enters through which agent owns the job |
| The SOM's role: tested both the proposal's role (map cells own machines inside an agent) and a new one (the map is the summary agents exchange, used to give 8-GPU machines to agents with big jobs) (D19) | The proposal's role loses to best-fit (Phase 3). The new role cuts waiting by 28-53% compared with sharing one demand number in 7 of 8 cases with 4-5 agents (not with 2 agents) |
| A third summary for the exchange: a job-size count (the agent's recent work in 4 size groups: 1, 2-4, 5-8, over 8 GPUs; 112 B) next to one number and the SOM map (experiment A) | To check whether the SOM adds anything beyond job sizes. With 4-5 agents the size count cut mean wait in 8 of 8 settings (16-54%), close to the SOM summary at 1/29 of the bytes |
| Each agent's GPU budget follows its current need: GPUs in use plus GPUs its waiting jobs ask for (D20) | The first version used recent arrivals, which ignored jobs still waiting; "need" was better for every design. Both are reported |
| 3 seeds per design, reporting the median and the range (min-max); the proposal said 10 seeds and the interquartile range (D21) | Time. With 3 seeds an interquartile range means little, so the range is shown. 10 seeds are planned for further work |
| RQ3 does not sweep cluster size. A test shows the summary size is the same for 4 and 40 machines; the benchmark varies map size and number of agents instead | H3 (size independent of the cluster) holds by construction, so a sweep would only confirm that |
| A backfill queue was added as an extra option; strict FIFO stays the default (D18) | Strict FIFO lets one big job block everyone behind it, which makes long waits longer than in the real trace |

## Architecture decisions (Oct 25, 2026; updated Dec 7)

| # | Question | Decision | Why |
|---|---|---|---|
| 1 | How do agents run? | Each agent is a separate MPI process (mpi4py). The same agent code also runs in a one-process mode, where the exchange is a plain list. | Separate processes exchange real messages, so coordination bytes are measured on real traffic. The one-process mode is faster to sweep, and `scripts/check_mpi_equals_local.py` checks that both give the same schedule. |
| 2 | What if two agents pick the same GPUs? | Each agent owns a set of machines and places jobs only there. Ownership is recomputed at every exchange; only fully idle machines change owner (D14). | No conflicts and no central process. GPUs idle in one agent's share stay unused until the next exchange: a staleness cost RQ2 measures. |
| 3 | Which agent handles which jobs? | The 15 VCs are grouped into k agents (k = 2 to 5): largest VC first, each to the agent with the fewest jobs so far. | Every job has an agent, and RQ1 can vary 2 to 5 agents. One VC holds 46.5% of jobs, so agents are uneven. |
| 4 | How do agents exchange? | At the end of every window of τ simulated seconds: (1) Allgather of each agent's fixed-size summary (the map and its per-cell demand, one demand number, or a 4-number job-size count, plus 10 numbers: idle and owned machines by size, the front job's GPUs, pending jobs, next event time); (2) allgather of the names of machines that move; (3) two allreduces: the earliest next event, and the number of pending jobs. Every agent computes the same re-division plan from the same summaries. | (1) is the coordination traffic RQ3 measures. (2) tells receivers which machines they got. (3) lets all agents skip windows in which nothing happens, and stop together. |

## How a multi-agent run works

1. Each agent loads the jobs of its VCs and starts with an even share of each machine size.
2. For τ simulated seconds, each agent works alone: its jobs arrive, its map is updated, jobs are placed on its own machines, jobs finish.
3. At the end of the window, all agents exchange (the three collectives in decision 4). This is the only point where they wait for each other; the wait for the slowest agent is part of the measured exchange time.
4. Each agent averages the maps (if maps are shared), every agent computes the same plan, idle machines move, and agents that received machines start waiting jobs.
5. When all jobs are done, per-job results are gathered on one process for the metrics.

## To revisit

| Item | Status |
|---|---|
| How VCs are grouped into agents: by job count vs by GPU-hours | Open (job count used) |
| How re-balancing handles a machine that still has running jobs, and how the first split is made | Decided: only idle machines move (D14); even first split by size |
| Rerun each new scheduler on all three cluster options (list, log, max) | Not done; planned as robustness runs |
| Almost nothing waits at real cluster size: shrink the cluster or add team limits? | Decided: calibrated 93% cluster (D17). Team limits need a trace that records them (Helios) |
| Compare our waiting times with the real Philly cluster's | Done (`scripts/compare_waits.py`) |
| Check that GPUs in use never exceed a machine's size on the real run | Done: assertions in every run |
| Test the MPI install (mpi4py) on Python 3.14 | Done |
| Cheaper map exchange, e.g. only changed cells  | Bytes and time measured (`scripts/bench_exchange.py`); placement quality not yet |
| Limitations to state: split jobs don't run slower; times in the daylight-saving hour on Nov 5, 2017; no team quotas or start-up delay; laptop MPI timings are a lower bound | Paper |
| Expand related work  | Final paper |
| Next directions: agents passing jobs or idle GPUs; perfect-runtime upper bound; a second trace with team quotas (Helios) | Final paper (future work) and capstone. The size-histogram summary is done (experiment A) |
