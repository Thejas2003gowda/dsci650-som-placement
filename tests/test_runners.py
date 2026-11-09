"""Tests for scripts/run_baselines.py on a tiny made-up trace."""

from scripts import run_baselines
from sim.machines import write_machines


def test_every_baseline_is_in_the_run_list():
    runs = run_baselines.configs(["c.csv"])
    assert len(runs) == 1 + 2 * (2 + 10)    # Update I model + 2 queues x (2 fits + 10 random seeds)
    assert ("c.csv", "fifo", "least_loaded", False, 0) in runs
    assert sorted(seed for _, q, fit, _, seed in runs if q == "sjf" and fit == "random") == list(range(10))


def test_run_one_returns_a_full_row(tmp_path):
    jobs = tmp_path / "jobs.csv"
    jobs.write_text(
        "job_id,vc,user,status,submit_time,num_gpus,runtime_gpu,runtime_span,first_start\n"
        "j1,v,u,Pass,2017-10-01 09:00:00,2,600,600,2017-10-01 09:00:00\n"
        "j2,v,u,Pass,2017-10-01 09:01:00,2,600,600,2017-10-01 09:01:00\n"
    )
    machines = tmp_path / "m.csv"
    write_machines({"a": 2}, machines)
    run_baselines.load_worker(str(jobs))
    row = run_baselines.run_one((str(machines), "fifo", "best_fit", True, 0))
    assert set(row) == set(run_baselines.COLUMNS)
    assert row["jobs"] == 2                  # both arrive in the busy weeks
    assert row["mean_wait_min"] == 4.5       # j2 waits from 09:01 to 09:10 = 9 min; mean of 0 and 9
    assert row["over10_pct"] == 0.0
