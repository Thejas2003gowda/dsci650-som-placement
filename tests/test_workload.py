"""Tests for scripts/workload.py on tiny made-up jobs, checked by hand."""

import numpy as np
import pytest

from scripts.workload import (
    arrival_stats,
    average_demand,
    by_week,
    gpus_for_load,
    real_waits,
    runtime_stats,
    size_groups,
    zero_wait_busy,
)


def arr(*values):
    return np.array(values, dtype=np.int64)


def test_arrivals_per_hour_and_burstiness():
    # Hour 0: 2 jobs, hour 1: 3 jobs. Mean 2.5, variance 0.25 -> ratio 0.1.
    s = arrival_stats(arr(0, 10, 3600, 3610, 3620))
    assert s["jobs per hour (mean)"] == 2.5
    assert s["jobs in the busiest hour"] == 3
    assert s["variance / mean of jobs per hour"] == pytest.approx(0.1)
    assert s["hours with no arrival (%)"] == 0.0


def test_empty_hours_are_counted():
    # Jobs in hour 0 and hour 2; hour 1 is empty.
    s = arrival_stats(arr(0, 7200))
    assert s["hours with no arrival (%)"] == pytest.approx(100 / 3)


def test_size_groups_share_of_jobs_and_gpu_hours():
    # GPU-seconds: 10 + 10 + 20 + 80 + 160 = 280.
    gpus = arr(1, 1, 2, 8, 16)
    runtime = arr(10, 10, 10, 10, 10)
    rows = {name: (count, pj, ph) for name, count, pj, ph in size_groups(gpus, runtime)}
    assert rows["1 GPU"] == (2, 40.0, pytest.approx(20 / 280 * 100))
    assert rows["2-4 GPUs"][0] == 1
    assert rows["5-8 GPUs"][2] == pytest.approx(80 / 280 * 100)
    assert rows[">8 GPUs"] == (1, 20.0, pytest.approx(160 / 280 * 100))


def test_longest_runtime_in_days():
    assert runtime_stats(arr(60, 86400 * 2))["longest (days)"] == 2.0


def test_average_demand():
    # Job A: 2 GPUs for 100 s from t=0. Job B: 4 GPUs for 50 s from t=50.
    # GPU-seconds 200 + 200 = 400; last end at t=100 -> 4 GPUs busy on average.
    demand, window = average_demand(arr(0, 50), arr(2, 4), arr(100, 50))
    assert (demand, window) == (4.0, 100)
    assert gpus_for_load(demand, 0.5) == 8.0


def test_zero_wait_busy_curve():
    samples, busy = zero_wait_busy(arr(0, 50), arr(2, 4), arr(100, 50), step=25)
    assert samples.tolist() == [0, 25, 50, 75, 100]
    assert busy.tolist() == [2, 2, 6, 6, 0]   # both jobs end at t=100


def test_finish_counts_before_start_at_same_second():
    # A (2 GPUs) ends at t=10, exactly when B (3 GPUs) arrives: busy at t=10 is 3, not 5.
    _, busy = zero_wait_busy(arr(0, 10), arr(2, 3), arr(10, 10), step=10)
    assert busy.tolist() == [2, 3, 0]


def test_by_week_counts_jobs_and_mean_busy():
    week = 7 * 86400
    samples = arr(0, 3600, week, week + 3600)
    busy = arr(4, 6, 10, 10)
    rows = by_week(arr(0, 5, week + 1), samples, busy)
    assert rows == [(0, 2, 5.0), (1, 1, 10.0)]


def test_real_waits_from_first_start(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(
        "job_id,vc,user,status,submit_time,num_gpus,runtime_gpu,runtime_span,first_start\n"
        "j1,v,u,Pass,2017-10-01 09:00:00,1,30,30,2017-10-01 09:00:05\n"
        "j2,v,u,Pass,2017-10-01 09:01:00,2,40,50,2017-10-01 09:31:00\n"
    )
    assert real_waits(path).tolist() == [5, 1800]


def test_real_waits_without_column_is_none(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(
        "job_id,vc,user,status,submit_time,num_gpus,runtime_gpu,runtime_span\n"
        "j1,v,u,Pass,2017-10-01 09:00:00,1,30,30\n"
    )
    assert real_waits(path) is None
