"""Draw the workload figures for the Update II slides.

  1_jobs_per_week.png       jobs arriving each week; busy weeks shaded
  2_demand_vs_capacity.png  GPUs the jobs would use each hour if nobody waited, vs cluster sizes
  3_size_groups.png         share of jobs vs share of GPU-hours, by job size
  4_runtime_cdf.png         share of jobs that finish within a given runtime (log scale)

Uses the same functions as scripts/workload.py, so the figures match its numbers.

Run from the repository root:
    python3 -m scripts.figures_workload data/jobs.csv data/machines_log.csv results/figures
"""

import argparse
import os
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")   # draw to files; no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from scripts.workload import as_arrays, size_groups, zero_wait_busy
from sim.machines import load_machines
from sim.metrics import BUSY_FROM, BUSY_TO, TIME_FORMAT
from sim.simulator import first_submit, load_jobs_csv

# Colors from the dataviz skill's reference palette (validated: 2 slots pass every check).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
BAND = "#f0efec"


def style(ax, title, xlabel, ylabel):
    """Shared look: title, axis labels with units, light grid, no box."""
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=22)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def shade_busy_weeks(ax):
    """Grey band over the busy weeks, labelled at the top."""
    lo = datetime.strptime(BUSY_FROM, TIME_FORMAT)
    hi = datetime.strptime(BUSY_TO, TIME_FORMAT)
    ax.axvspan(lo, hi, color=BAND, zorder=0)
    # Label sits just above the plot so it never covers a bar or the line.
    ax.text(lo + (hi - lo) / 2, 1.01, f"busy weeks: {lo:%b %d} to {hi - timedelta(days=1):%b %d}",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=TEXT_2, fontsize=9)


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def jobs_per_week(arrival, start, path):
    week = 7 * 86400
    counts = np.bincount(arrival // week)
    days = [start + timedelta(weeks=w) for w in range(len(counts))]
    fig, ax = plt.subplots(figsize=(8, 4))
    shade_busy_weeks(ax)
    ax.bar(days, counts, width=6, color=BLUE, align="edge")   # 6-day bars leave a 1-day gap
    style(ax, "Jobs arriving per week (Philly trace)", "week", "jobs per week")
    date_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def demand_vs_capacity(arrival, gpus, runtime, start, capacities, path):
    samples, busy = zero_wait_busy(arrival, gpus, runtime)
    times = [start + timedelta(seconds=int(s)) for s in samples]
    fig, ax = plt.subplots(figsize=(8, 4))
    shade_busy_weeks(ax)
    ax.plot(times, busy, color=BLUE, linewidth=1.2)
    for name, capacity in capacities:
        ax.axhline(capacity, color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(times[0], capacity, f" {name}: {capacity:,} GPUs", va="bottom", color=TEXT_2, fontsize=9)
    style(ax, "GPUs the jobs would use if no job waited (hourly)", "time", "GPUs busy")
    date_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def size_group_shares(gpus, runtime, path):
    rows = size_groups(gpus, runtime)
    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    jobs = ax.bar(x - width / 2 - 0.01, [r[2] for r in rows], width, color=BLUE, label="% of jobs")
    hours = ax.bar(x + width / 2 + 0.01, [r[3] for r in rows], width, color=ORANGE, label="% of GPU-hours")
    for bars in (jobs, hours):
        ax.bar_label(bars, fmt="%.1f%%", padding=2, color=TEXT, fontsize=9)
    ax.set_xticks(x, names)
    style(ax, "Most jobs use 1 GPU; most GPU-hours come from 5-8 GPU jobs", "job size", "share (%)")
    ax.legend(frameon=False, labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def runtime_cdf(runtime, path):
    minutes = np.sort(runtime) / 60
    share = np.arange(1, len(minutes) + 1) / len(minutes) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.maximum(minutes, 1 / 60), share, color=BLUE, linewidth=2)
    ax.set_xscale("log")
    ticks = [1 / 60, 1, 10, 60, 1440, 10080, 86400]
    ax.set_xticks(ticks, ["1 s", "1 min", "10 min", "1 h", "1 day", "1 week", "60 days"])
    ax.minorticks_off()
    for p in (50, 99):
        value = np.percentile(minutes, p)
        ax.plot([value], [p], "o", color=BLUE, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"p{p}: {value:,.0f} min", (value, p), textcoords="offset points", xytext=(8, -14),
                    color=TEXT, fontsize=9)
    longest = minutes.max()
    ax.plot([longest], [100], "o", color=BLUE, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(f"longest: {longest / 1440:.1f} days", (longest, 100), textcoords="offset points",
                xytext=(-8, 8), ha="right", color=TEXT, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style(ax, "Runtime of jobs (time on GPUs)", "runtime (log scale)", "jobs finished within (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw the workload figures.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", nargs="+", help="cluster options to draw as lines, e.g. data/machines_log.csv")
    parser.add_argument("--out", default="results/figures", help="folder for the PNGs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    arrival, gpus, runtime = as_arrays(load_jobs_csv(args.jobs))
    start = datetime.strptime(first_submit(args.jobs), TIME_FORMAT)
    capacities = [(os.path.basename(p).replace("machines_", "").replace(".csv", ""),
                   sum(load_machines(p).values())) for p in args.machines]

    jobs_per_week(arrival, start, os.path.join(args.out, "1_jobs_per_week.png"))
    demand_vs_capacity(arrival, gpus, runtime, start, capacities, os.path.join(args.out, "2_demand_vs_capacity.png"))
    size_group_shares(gpus, runtime, os.path.join(args.out, "3_size_groups.png"))
    runtime_cdf(runtime, os.path.join(args.out, "4_runtime_cdf.png"))
    print(f"4 figures written to {args.out}")


if __name__ == "__main__":
    main()
