# AI usage

## Tools

- Claude (claude.ai), Oct 14-19, 2026: an early prototype simulator. Discarded on Oct 23; no code from it is in this repo.
- Claude (claude.ai), Oct 23-26, 2026 (Update I): planning, exploring the trace data, writing code in small steps from my decisions, and slide layout.
- Claude (claude.ai), Nov 8 to Dec 2026, with read and write access to this repo folder that I granted: a written execution plan, writing code, tests and scripts straight into this repo, running them on a copy of my data, analysing the results, drawing figures, drafting README sections, the plan, DESIGN.md changes and this file, and drafting messages about results and next steps.

## How I worked with AI

- **Oct 23-26 (Update I):** Claude proposed each step; I approved or changed it before anything was written. Claude wrote the code one small piece at a time; I ran every step on my machine and made each commit.
- **From Nov 8:** to finish in time, I switched to a plan-then-execute mode. I approved a written plan with numbered decisions D1-D21 (`ai_planning/2026-11-08-update2-plan.md`). For each phase, Claude wrote the code and tests in its own workspace, tested them on a copy of my data, and wrote the files into this repo. I ran the tests and every experiment on my Mac and made every commit.
- **Who decided what:** the design decisions are recorded in the plan. D19 (test both roles of the SOM) is mine. Claude took four decisions when I had not answered, and recorded them with reasons: D17 (calibrated 93% cluster), D18 (backfill as an extra queue), D20 (agent GPU budget from current need), D21 (3 seeds). D20 was changed after seeing first results; both versions are reported in the plan. One exploratory variant ("pack partly used machines first") was tried and not adopted; it is also recorded there.
- **Commit labels:** three commits on Nov 15 ("README steps 13-16; plan with Phase 3-4 results", "Add --workers option to limit CPU cores", "Add RQ1-RQ3 figures script; README step 17") have no AI label. Their content is AI-written or AI-drafted, as listed below.

## What was AI-generated

| Part | Mostly AI? |
|---|---|
| README.md | Skeleton: mine. Everything else (data decisions, run steps, results summary): AI-drafted from my decisions |
| AI_USAGE.md | This version: AI-drafted from the commit history and the plan; checked and corrected by me |
| DESIGN.md | Yes, written from my decisions (Oct 25 version and the Dec changes) |
| ai_planning/2026-11-08-update2-plan.md | Yes: AI-drafted plan from my decisions, with Claude's analysis of each phase's results |
| .gitignore | No |
| requirements.txt | First version mine; mpi4py and matplotlib added by AI |
| sim/ (trace, machines, cluster, simulator, metrics, estimator, som, som_placement, agents) | Yes |
| tests/ (all 10 test files, 94 tests) | Yes |
| scripts/ (compare_runtimes, mpi_hello, workload, compare_waits, figures_workload, calibrate_cluster, run_baselines, figures_som, run_agents, check_mpi_equals_local, bench_exchange, figures_rq, compare_summaries) | Yes |
| Figures in results/figures | Drawn by the AI-written scripts above; run by me on my Mac |
| Analysis of results (numbers in the plan) | AI, from my result files; I re-ran every experiment on my Mac |
| Update I slides | Layout and wording by AI; content from my decisions |
| Final presentation | AI-generated; I gave the content and reviewed it |
| Final paper | Not made yet |

## How I checked it

| Part | How I checked it |
|---|---|
| sim/trace.py | Tests pass. Re-ran on the raw trace after adding first_start: 117,325 jobs in the log, 111,856 kept, 72 "ran on no GPU" and 161 "no usable attempt", the same counts as in the README |
| scripts/compare_runtimes.py | Ran it on the real data; used its numbers to choose runtime_gpu |
| sim/machines.py | Tests pass; GPU totals (2,490 / 2,336 / 3,918) match the earlier data check |
| sim/cluster.py, sim/simulator.py | Tests on tiny traces with hand-worked answers. Real runs: makespan 136.9 days matches the trace length. After each change, earlier baseline numbers stayed the same (checked by AI) |
| sim/som.py, sim/som_placement.py | Tests: the BMU is the closest cell; an update moves the BMU most and far cells least. A 1 x 1 map gives exactly the same schedule as best-fit (test), so any difference comes from the map |
| sim/agents.py | One agent gives exactly the single-scheduler schedule (test). MPI agents give exactly the one-process schedule for 2, 3 and 4 agents on part of the trace (AI). Full trace with 5 agents, all four designs: identical (I ran it on my Mac, Dec 7) |
| Whole test suite | 86 tests pass on my Mac (Nov 15); 94 after experiment A (Dec 9) |
| Experiments | All run on my Mac (baselines, RQ1 192 runs, RQ2 30 runs, exchange benchmark k = 2-8, SOM map-size sweep, experiment A 48 runs). My RQ2 results were identical to Claude's earlier run of the same code, run by run |
| Experiment A (size-count summary, `share="hist"` in sim/agents.py) | 8 new tests, including a hand-worked plan; I ran the 48 runs on my Mac (Dec 9) |
| Figures | Checked axis labels and units by eye; numbers match the result files |

