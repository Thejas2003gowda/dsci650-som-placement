"""Experiment A: does the SOM summary beat a plain job-size histogram?

All three summaries use best-fit inside each agent and the same GPU budget
(each agent's need). They differ only in what decides who gets the 8-GPU machines:
  demand  one number: no job sizes, machines dealt biggest first by budget
  som     the SOM map: big-job share = demand in cells whose typical job has >= 5 GPUs
  hist    a histogram: big-job share = demand of jobs with >= 5 GPUs, counted directly

Prints the mean wait (minutes, median over seeds, range in brackets) for each
cluster, queue and number of agents, and the change of "som" and "hist"
against "demand" (negative = less waiting).

Run from the repository root, after rq1 and the hist runs (see scripts/run_agents.py):
    python3 -m scripts.compare_summaries results/agents_rq1.csv results/agents_hist.csv
"""

import argparse

import pandas as pd

SHARES = ("demand", "som", "hist")


def cell(group):
    waits = group["mean_wait_min"]
    return f"{waits.median():.1f} [{waits.min():.1f}-{waits.max():.1f}]"


def main():
    parser = argparse.ArgumentParser(description="Compare the three summaries (experiment A).")
    parser.add_argument("csvs", nargs="+", help="run_agents.py outputs, e.g. results/agents_rq1.csv results/agents_hist.csv")
    args = parser.parse_args()

    runs = pd.concat([pd.read_csv(path) for path in args.csvs])
    runs = runs[(runs["experiment"] == "rq1") & (runs["inside"] == "best_fit")]
    missing = set(SHARES) - set(runs["share"])
    assert not missing, f"no best-fit runs for: {sorted(missing)}"

    rows = []
    for (cluster, queue, k), group in runs.groupby(["cluster", "queue", "k"]):
        by_share = {share: group[group["share"] == share] for share in SHARES}
        median = {share: by_share[share]["mean_wait_min"].median() for share in SHARES}
        rows.append({
            "cluster": cluster, "queue": queue, "k": k,
            **{share: cell(by_share[share]) for share in SHARES},
            "som vs demand": f"{100 * (median['som'] / median['demand'] - 1):+.0f}%",
            "hist vs demand": f"{100 * (median['hist'] / median['demand'] - 1):+.0f}%",
            "hist vs som": f"{100 * (median['hist'] / median['som'] - 1):+.0f}%",
        })
    print("Mean wait in minutes, median over seeds [min-max]; best-fit inside every agent")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
