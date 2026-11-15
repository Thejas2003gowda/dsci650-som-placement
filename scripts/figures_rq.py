"""Figures for the research questions, drawn from the result files.

  7_rq1_median_jct.png  RQ1: median JCT vs number of agents, 4 designs, both clusters (SJF),
                        with the central scheduler and the H1 band (+15%)
  8_rq1_mean_wait.png   RQ1: mean wait vs number of agents (shows the gap median JCT hides)
  9_rq2_staleness.png   RQ2: mean wait vs time between exchanges (k = 5, 93% cluster, SJF)
  10_rq3_exchange.png   RQ3: bytes and time of one exchange vs agents and map size

Lines are the median over seeds; bars show the range (min to max) over the seeds.
Designs without a SOM give the same result for every seed, so they have no bar.

Needs results/baselines.csv, results/agents_rq1.csv, results/agents_rq2.csv and
results/bench_exchange.csv (a figure is skipped if its file is missing).

Run from the repository root:
    python3 -m scripts.figures_rq
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures_workload import BLUE, GRID, ORANGE, TEXT, TEXT_2, style

AQUA = "#1baf7a"     # categorical slots 3 and 4 of the dataviz reference palette;
YELLOW = "#eda100"   # they are faint on white, so every line also has its own marker and label

# (inside, share) -> label, colour, marker
DESIGNS = {
    ("best_fit", "demand"): ("no SOM: best-fit + one number", BLUE, "o"),
    ("best_fit", "som"): ("SOM summary shared, best-fit inside", ORANGE, "s"),
    ("som", "demand"): ("SOM cells inside only", AQUA, "^"),
    ("som", "som"): ("SOM inside and shared", YELLOW, "D"),
}
CLUSTERS = (("machines_log.csv", "real-size cluster (2,336 GPUs)"),
            ("machines_log_93.csv", "busier cluster (93%, 2,172 GPUs)"))


def read(path):
    if not os.path.exists(path):
        print(f"skipped: {path} not found")
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def central(baselines, cluster, column, queue="sjf"):
    """The central scheduler's value: one queue, best-fit placement, locality on."""
    row = [r for r in baselines if r["cluster"] == cluster and r["queue"] == queue
           and r["fit"] == "best_fit" and r["locality"] == "True"][0]
    return float(row[column])


def line_with_range(ax, xs, groups, color, marker, label):
    """Median line over seeds, with a bar from min to max at each point."""
    med = [np.median(g) for g in groups]
    low = [med[i] - min(g) for i, g in enumerate(groups)]
    high = [max(g) - med[i] for i, g in enumerate(groups)]
    ax.errorbar(xs, med, yerr=[low, high], color=color, marker=marker, markersize=7, linewidth=2,
                capsize=3, elinewidth=1, markeredgecolor="white", markeredgewidth=1.2, label=label)
    return med


def rq1_figure(rows, baselines, column, ylabel, title, path, band=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ks = sorted({int(r["k"]) for r in rows})
    for ax, (cluster, name) in zip(axes, CLUSTERS):
        ref = central(baselines, cluster, column)
        if band:
            ax.axhspan(ref, ref * 1.15, color="#f0efec", zorder=0)
            # Label at the band's bottom right, just above the central line, where no line runs.
            ax.text(ks[-1] + 0.55, ref * 1.005, "shaded: H1, within 15% of central", ha="right", va="bottom",
                    color=TEXT_2, fontsize=8)
        ax.axhline(ref, color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(ks[0] - 0.25, ref, "central", va="bottom", color=TEXT_2, fontsize=8)
        for (inside, share), (label, color, marker) in DESIGNS.items():
            groups = [[float(r[column]) for r in rows if r["cluster"] == cluster and r["queue"] == "sjf"
                       and int(r["k"]) == k and r["inside"] == inside and r["share"] == share] for k in ks]
            line_with_range(ax, ks, groups, color, marker, label)
        ax.set_xticks(ks)
        ax.set_xlim(ks[0] - 0.3, ks[-1] + 0.6)
        style(ax, name, "number of agents (k)", ylabel)
    axes[0].legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rq2_figure(rows, baselines, path):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    taus = sorted({float(r["tau"]) for r in rows})
    cluster = rows[0]["cluster"]
    ref = central(baselines, cluster, "mean_wait_min")
    ax.axhline(ref, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(taus[-1], ref, " central", va="bottom", color=TEXT_2, fontsize=8)
    for share in ("demand", "som"):
        label, color, marker = DESIGNS[("best_fit", share)]
        groups = [[float(r["mean_wait_min"]) for r in rows if float(r["tau"]) == t and r["share"] == share]
                  for t in taus]
        med = line_with_range(ax, taus, groups, color, marker, label)
        ax.annotate(label.split(":")[0] if share == "demand" else "SOM summary", (taus[-1], med[-1]),
                    textcoords="offset points", xytext=(8, -3), color=TEXT, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(taus, [f"{t:g}" for t in taus])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    style(ax, "RQ2: mean wait vs time between exchanges",
          "time between exchanges, tau (s, log scale)", "mean wait, busy weeks (min)")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper right")
    ax.text(0.01, 0.02, "k = 5 agents, 93% cluster, SJF, best-fit inside", transform=ax.transAxes,
            ha="left", va="bottom", color=TEXT_2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rq3_figure(rows, path):
    methods = (("allgather", 1.0, "Allgather (full maps)", BLUE, "o"),
               ("allreduce", 1.0, "Allreduce (sum of maps)", ORANGE, "s"),
               ("changed", 0.05, "changed cells only (5%)", AQUA, "^"))

    def pick(method, share, **match):
        return [r for r in rows if r["method"] == method and float(r["changed_share"]) == share
                and all(r[k] == str(v) for k, v in match.items())]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ks = sorted({int(r["k"]) for r in rows})
    for method, share, label, color, marker in methods:
        got = sorted(pick(method, share, map="10x10"), key=lambda r: int(r["k"]))
        axes[0].plot([int(r["k"]) for r in got], [int(r["bytes_per_agent"]) / 1000 for r in got],
                     color=color, marker=marker, markersize=7, linewidth=2, label=label,
                     markeredgecolor="white", markeredgewidth=1.2)
        got = sorted(pick(method, share, k=5), key=lambda r: int(r["cells"]))
        axes[1].plot([int(r["cells"]) for r in got], [int(r["bytes_per_agent"]) / 1000 for r in got],
                     color=color, marker=marker, markersize=7, linewidth=2, label=label,
                     markeredgecolor="white", markeredgewidth=1.2)
        got = sorted(pick(method, share, map="10x10"), key=lambda r: int(r["k"]))
        axes[2].errorbar([int(r["k"]) for r in got], [float(r["ms_median"]) * 1000 for r in got],
                         yerr=[[(float(r["ms_median"]) - float(r["ms_min"])) * 1000 for r in got],
                               [(float(r["ms_max"]) - float(r["ms_median"])) * 1000 for r in got]],
                         color=color, marker=marker, markersize=7, linewidth=2, capsize=3, label=label,
                         markeredgecolor="white", markeredgewidth=1.2)
    axes[0].set_xticks(ks)
    style(axes[0], "Bytes vs agents (10 x 10 map)", "number of agents (k)", "KB each agent receives per exchange")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    cells = sorted({int(r["cells"]) for r in rows})
    axes[1].set_xticks(cells, [f"{int(c ** 0.5)}x{int(c ** 0.5)}" for c in cells])
    axes[1].minorticks_off()
    style(axes[1], "Bytes vs map size (k = 5)", "map size (log scale)", "KB per agent per exchange (log)")
    axes[2].set_xticks(ks)
    axes[2].axvline(4.5, color=GRID, linewidth=1)
    axes[2].text(4.55, 0.97, "more processes than fast cores", transform=axes[2].get_xaxis_transform(),
                 va="top", color=TEXT_2, fontsize=8)
    style(axes[2], "Time per exchange (10 x 10 map)", "number of agents (k)", "microseconds per exchange")
    axes[0].legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper left")
    fig.suptitle("RQ3: cost of one map exchange (Apple M5 laptop, shared memory: times are a lower bound)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw the RQ1-RQ3 figures.")
    parser.add_argument("--results", default="results", help="folder with the result CSV files")
    parser.add_argument("--out", default="results/figures", help="folder for the PNGs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    baselines = read(os.path.join(args.results, "baselines.csv"))
    rq1 = read(os.path.join(args.results, "agents_rq1.csv"))
    rq2 = read(os.path.join(args.results, "agents_rq2.csv"))
    bench = read(os.path.join(args.results, "bench_exchange.csv"))
    drawn = []
    if baselines and rq1:
        rq1_figure(rq1, baselines, "median_jct_min", "median JCT, busy weeks (min)",
                   "RQ1: agents vs one central scheduler, median JCT (SJF queue)",
                   os.path.join(args.out, "7_rq1_median_jct.png"), band=True)
        rq1_figure(rq1, baselines, "mean_wait_min", "mean wait, busy weeks (min)",
                   "RQ1: agents vs one central scheduler, mean wait (SJF queue)",
                   os.path.join(args.out, "8_rq1_mean_wait.png"))
        drawn += ["7_rq1_median_jct.png", "8_rq1_mean_wait.png"]
    if baselines and rq2:
        rq2_figure(rq2, baselines, os.path.join(args.out, "9_rq2_staleness.png"))
        drawn.append("9_rq2_staleness.png")
    if bench:
        rq3_figure(bench, os.path.join(args.out, "10_rq3_exchange.png"))
        drawn.append("10_rq3_exchange.png")
    print(f"{len(drawn)} figures written to {args.out}: {', '.join(drawn)}")


if __name__ == "__main__":
    main()
