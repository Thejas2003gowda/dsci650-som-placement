"""What is the SOM doing? Two figures for the slides.

  5_som_map.png        the trained 10 x 10 map: for each cell, how many jobs it got,
                       their mean GPU count and their median runtime
  6_som_map_size.png   mean wait (busy weeks) vs map size, FIFO and SJF queues;
                       a 1 x 1 map is exactly best-fit (tests/test_simulator.py)

Also writes results/som_size_sweep.csv (one row per run).

Run from the repository root:
    python3 -m scripts.figures_som data/jobs.csv data/machines_log_93.csv
"""

import argparse
import csv
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from scripts.figures_workload import BLUE, GRID, ORANGE, TEXT, TEXT_2, style
from sim import metrics
from sim.machines import load_machines
from sim.simulator import first_submit, load_jobs_csv, simulate
from sim.som_placement import SomPlacer

SIZES = (1, 2, 3, 5, 10)
SEEDS = (0, 1, 2)
QUEUES = ("fifo", "sjf")
# Sequential blue ramp from the dataviz skill's reference palette (light -> dark).
RAMP = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

JOBS = None
FIRST = None


def load_worker(jobs_path):
    global JOBS, FIRST
    JOBS = load_jobs_csv(jobs_path)
    FIRST = first_submit(jobs_path)


def run_size(config):
    """Mean wait (min) of busy-week jobs for one (machines file, queue, map size, seed)."""
    path, queue, size, seed = config
    results = simulate(JOBS, load_machines(path), fit="som", som_size=size, queue=queue, seed=seed)
    arrival = np.array([r["arrival"] for r in results])
    wait = np.array([r["wait"] for r in results])
    busy = metrics.arrival_window(arrival, FIRST)
    return {"queue": queue, "size": size, "seed": seed, "mean_wait_min": wait[busy].mean() / 60,
            "over10_pct": (wait[busy] > 600).mean() * 100}


def map_figure(jobs, machines, path):
    """Train a 10 x 10 map during a FIFO run, then show what each cell holds."""
    placer = SomPlacer(machines, rows=10, cols=10, seed=0)
    simulate(jobs, machines, fit="som", placer=placer)
    cells = placer.som.cells
    count = np.zeros(cells)
    gpus = [[] for _ in range(cells)]
    runtime = [[] for _ in range(cells)]
    for i, cell in placer.cell_of_job.items():
        count[cell] += 1
        gpus[cell].append(jobs[i]["num_gpus"])
        runtime[cell].append(jobs[i]["runtime"] / 60)
    mean_gpus = np.array([np.mean(g) if g else np.nan for g in gpus])
    median_minutes = np.array([np.median(r) if r else np.nan for r in runtime])

    panels = [
        ("jobs mapped to the cell", count, False, "{:,.0f}"),
        ("mean GPUs per job", mean_gpus, False, "{:.1f}"),
        ("median runtime (min, log colour)", median_minutes, True, "{:,.0f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (title, values, log, fmt) in zip(axes, panels):
        grid = values.reshape(10, 10)
        shown = np.log10(np.maximum(grid, 0.1)) if log else grid
        ax.imshow(shown, cmap=RAMP)
        top = np.nanmax(shown)
        for (r, c), v in np.ndenumerate(grid):
            if not np.isnan(v):
                dark = shown[r, c] > np.nanmin(shown) + 0.6 * (top - np.nanmin(shown))
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=6,
                        color="white" if dark else TEXT)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("What the 10 x 10 SOM learned (FIFO run, 93% cluster): neighbouring cells hold similar jobs",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))   # leave room for the title above the panels
    fig.savefig(path, dpi=200)
    plt.close(fig)


def size_figure(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(SIZES))
    for queue, color in zip(QUEUES, (BLUE, ORANGE)):
        medians = [np.median([r["mean_wait_min"] for r in rows if r["queue"] == queue and r["size"] == s])
                   for s in SIZES]
        ax.plot(x, medians, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=queue.upper())
        ax.annotate(queue.upper(), (x[-1], medians[-1]), textcoords="offset points", xytext=(8, -3),
                    color=TEXT, fontsize=9)
    ax.set_xticks(x, [f"{s} x {s}" + (" (= best-fit)" if s == 1 else "") for s in SIZES])
    ax.set_xlim(-0.3, len(SIZES) - 0.4)
    style(ax, "Bigger maps make jobs wait longer (93% cluster, median of 3 seeds)",
          "SOM map size", "mean wait, busy weeks (min)")
    ax.legend(frameon=False, labelcolor=TEXT_2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Draw the SOM figures.")
    parser.add_argument("jobs", help="clean jobs, e.g. data/jobs.csv")
    parser.add_argument("machines", help="cluster, e.g. data/machines_log_93.csv")
    parser.add_argument("--out", default="results/figures", help="folder for the PNGs")
    parser.add_argument("--workers", type=int, default=None,
                        help="how many CPU cores to use (default: all). Fewer = slower and quieter, same results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    configs = [(args.machines, q, s, seed) for q in QUEUES for s in SIZES for seed in (SEEDS if s > 1 else (0,))]
    with Pool(processes=args.workers, initializer=load_worker, initargs=(args.jobs,)) as pool:
        rows = pool.map(run_size, configs, chunksize=1)
    csv_path = os.path.join(os.path.dirname(args.out.rstrip("/")) or ".", "som_size_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for q in QUEUES:
        line = ", ".join(f"{s}x{s}: {np.median([r['mean_wait_min'] for r in rows if r['queue'] == q and r['size'] == s]):.1f}"
                         for s in SIZES)
        print(f"{q} mean wait (min) by map size: {line}")

    size_figure(rows, os.path.join(args.out, "6_som_map_size.png"))
    map_figure(load_jobs_csv(args.jobs), load_machines(args.machines), os.path.join(args.out, "5_som_map.png"))
    print(f"2 figures written to {args.out}; runs saved to {csv_path}")


if __name__ == "__main__":
    main()
