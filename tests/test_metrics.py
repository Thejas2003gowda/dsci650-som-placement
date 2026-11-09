"""Tests for sim/metrics.py on tiny made-up results, checked by hand."""

import numpy as np
import pytest

from sim.metrics import arrival_window, gpu_utilization, summary, wait_by_size


def arr(*values):
    return np.array(values, dtype=np.int64)


def test_arrival_window_picks_jobs_by_date():
    # First job at 2017-09-24 00:00. Window starts one day later, ends two days later.
    arrival = arr(0, 86400 - 1, 86400, 2 * 86400 - 1, 2 * 86400)
    mask = arrival_window(arrival, "2017-09-24 00:00:00", "2017-09-25 00:00:00", "2017-09-26 00:00:00")
    assert mask.tolist() == [False, False, True, True, False]


def test_wait_by_size_groups_and_thresholds():
    gpus = arr(1, 1, 8, 8)
    wait = arr(0, 120, 30, 900)   # seconds: 0, 2 min, 0.5 min, 15 min
    rows = {r[0]: r for r in wait_by_size(wait, gpus, np.ones(4, dtype=bool))}
    assert rows["1 GPU"][:4] == ("1 GPU", 2, 50.0, 0.0)
    assert rows["5-8 GPUs"][:4] == ("5-8 GPUs", 2, 50.0, 50.0)
    assert rows["all"][1] == 4
    assert rows["2-4 GPUs"][1] == 0    # empty group does not crash


def test_wait_by_size_respects_mask():
    rows = {r[0]: r for r in wait_by_size(arr(0, 600), arr(1, 1), np.array([False, True]))}
    assert rows["1 GPU"][1] == 1
    assert rows["1 GPU"][4] == 10.0   # median of the one included job, in minutes


def test_gpu_utilization_counts_only_the_window():
    # Cluster of 4 GPUs, window [10, 20).
    # Job A: 2 GPUs over [0, 15) -> 5 s inside. Job B: 4 GPUs over [18, 30) -> 2 s inside.
    # Busy GPU-seconds 2*5 + 4*2 = 18, out of 4 * 10 = 40.
    u = gpu_utilization(arr(0, 18), arr(15, 30), arr(2, 4), capacity=4, t0=10, t1=20)
    assert u == pytest.approx(18 / 40)


def test_summary_over_included_jobs():
    s = summary(arr(0, 0, 0), arr(0, 60, 0), arr(60, 180, 999), arr(1, 1, 1), np.array([True, True, False]))
    assert s["jobs"] == 2
    assert s["median JCT (min)"] == 2.0      # JCTs 1 and 3 min
    assert s["mean wait (min)"] == 0.5
    assert s["jobs that waited (%)"] == 50.0
