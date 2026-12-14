"""Tests for scripts/run_baselines.py on a tiny made-up trace."""

from scripts import run_baselines
from sim.machines import write_machines


def test_every_baseline_is_in_the_run_list():
    runs = run_baselines.configs(["c.csv"])
    # Update I model + fifo/sjf x (3 one-run fits + 2 x 10 seeds) + backfill x (2 + 10 seeds)
    assert len(runs) == 1 + 2 * (3 + 20) + (2 + 10)
    assert len(set(runs)) == len(runs)
    assert ("c.csv", "fifo", "least_loaded", False, 0) in runs
    assert sorted(seed for _, q, fit, _, seed in runs if q == "sjf" and fit == "random") == list(range(10))
    assert not [r for r in runs if r[1] == "fifo_backfill" and r[2] in ("least_loaded", "random")]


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


def test_agent_experiments_cover_every_design():
    from scripts import run_agents
    rq1 = run_agents.configs("rq1", ["c.csv"])
    # 2 queues x 4 values of k x 4 designs x 3 seeds
    assert len(rq1) == 2 * 4 * 4 * 3
    assert {(r[4], r[5]) for r in rq1} == {("best_fit", "demand"), ("best_fit", "som"), ("som", "demand"), ("som", "som")}
    # Experiment A: best-fit inside, histogram summary only -> 2 queues x 4 values of k x 3 seeds
    hist = run_agents.configs("rq1", ["c.csv"], insides=("best_fit",), shares=("hist",))
    assert len(hist) == 2 * 4 * 3 and {(r[4], r[5]) for r in hist} == {("best_fit", "hist")}
    rq2 = run_agents.configs("rq2", ["c.csv"])
    assert len(rq2) == 5 * 2 * 3
    assert {r[3] for r in rq2} == {10, 60, 300, 900, 3600}
