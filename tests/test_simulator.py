"""Tests for sim/simulator.py on tiny made-up traces, checked by hand."""

import pytest

from sim.simulator import load_jobs_csv, simulate, summarize


def job(name, arrival, gpus, runtime):
    return {"job_id": name, "arrival": arrival, "num_gpus": gpus, "runtime": runtime}


def by_id(results):
    return {r["job_id"]: r for r in results}


def test_job_on_empty_cluster_starts_at_once():
    r = by_id(simulate([job("j1", 0, 2, 10)], {"a": 4}))["j1"]
    assert (r["start"], r["end"], r["wait"], r["jct"]) == (0, 10, 0, 10)


def test_job_waits_until_gpus_are_free():
    # j1 takes all 4 GPUs until t=10; j2 arrives at t=5 and must wait.
    r = by_id(simulate([job("j1", 0, 4, 10), job("j2", 5, 2, 10)], {"a": 4}))
    assert (r["j2"]["start"], r["j2"]["end"], r["j2"]["wait"]) == (10, 20, 5)


def test_strict_fifo_small_job_waits_behind_big_one():
    # At t=2 one GPU is free and j3 needs only 1, but j2 is ahead of it.
    r = by_id(simulate([
        job("j1", 0, 3, 10),
        job("j2", 1, 4, 10),
        job("j3", 2, 1, 5),
    ], {"a": 4}))
    assert r["j2"]["start"] == 10
    assert r["j3"]["start"] == 20   # only after j2 finishes


def test_finish_is_handled_before_arrival_at_same_second():
    r = by_id(simulate([job("j1", 0, 2, 10), job("j2", 10, 2, 5)], {"a": 2}))
    assert r["j2"]["start"] == 10
    assert r["j2"]["wait"] == 0


def test_job_bigger_than_cluster_is_refused():
    with pytest.raises(AssertionError):
        simulate([job("j1", 0, 16, 10)], {"a": 8})


def test_arrival_is_seconds_after_first_job(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(
        "job_id,vc,user,status,submit_time,num_gpus,runtime_gpu,runtime_span\n"
        "j1,v,u,Pass,2017-10-01 09:00:00,1,30,30\n"
        "j2,v,u,Pass,2017-10-01 09:01:00,2,40,50\n"
    )
    jobs = load_jobs_csv(path)
    assert [j["arrival"] for j in jobs] == [0, 60]
    assert jobs[1]["runtime"] == 40   # runtime_gpu, not runtime_span


def test_summary_numbers():
    results = [
        {"jct": 60, "wait": 0, "end": 60},
        {"jct": 180, "wait": 120, "end": 86400},
    ]
    s = summarize(results)
    assert s["median JCT (min)"] == 2.0
    assert s["mean wait (min)"] == 1.0
    assert s["jobs that waited (%)"] == 50.0
    assert s["makespan (days)"] == 1.0


def ujob(name, user, arrival, gpus, runtime):
    return {"job_id": name, "user": user, "arrival": arrival, "num_gpus": gpus, "runtime": runtime}


def test_sjf_starts_the_shorter_estimated_job_first():
    # By t=103: user s has a finished 10 s job, user l a finished 100 s job.
    # Machines a and b are busy until 201 and 501. At 201 one GPU frees up:
    # SJF starts j4 (s, estimate 10) before j3 (l, estimate 100); FIFO does the opposite.
    jobs = [
        ujob("j0", "s", 0, 1, 10),
        ujob("j1", "l", 0, 1, 100),
        ujob("j2", "z", 101, 1, 100),
        ujob("j5", "z", 101, 1, 400),
        ujob("j3", "l", 102, 1, 100),
        ujob("j4", "s", 103, 1, 10),
    ]
    sjf = by_id(simulate(jobs, {"a": 1, "b": 1}, queue="sjf"))
    assert (sjf["j4"]["start"], sjf["j3"]["start"]) == (201, 211)
    fifo = by_id(simulate(jobs, {"a": 1, "b": 1}, queue="fifo"))
    assert (fifo["j3"]["start"], fifo["j4"]["start"]) == (201, 301)


def test_sjf_never_uses_runtimes_of_jobs_still_running():
    # j1 (user u) runs 0-1000. j2 (user v) and j3 (user u) wait for the one GPU.
    # Nothing has finished when they arrive, so both get the same default
    # estimate and arrival order decides: j2 first. If j1's runtime leaked
    # (1000 < default 3600), j3 would wrongly go first.
    jobs = [ujob("j1", "u", 0, 1, 1000), ujob("j2", "v", 1, 1, 10), ujob("j3", "u", 2, 1, 10)]
    r = by_id(simulate(jobs, {"a": 1}, queue="sjf"))
    assert (r["j2"]["start"], r["j3"]["start"]) == (1000, 1010)


def test_random_placement_repeats_with_the_same_seed():
    jobs = [job(f"j{i}", i, 1, 50) for i in range(30)]
    machines = {f"m{i}": 2 for i in range(10)}
    one = simulate(jobs, machines, fit="random", seed=7)
    two = simulate(jobs, machines, fit="random", seed=7)
    assert one == two


def test_backfill_starts_a_later_job_that_fits():
    # a has 4 GPUs. j1 uses 3 until t=10. j2 needs 4 (must wait); j3 needs 1 and fits now.
    jobs = [job("j1", 0, 3, 10), job("j2", 1, 4, 10), job("j3", 2, 1, 5)]
    strict = by_id(simulate(jobs, {"a": 4}, queue="fifo"))
    back = by_id(simulate(jobs, {"a": 4}, queue="fifo_backfill"))
    assert strict["j3"]["start"] == 20      # waits behind j2
    assert back["j3"]["start"] == 2         # jumps ahead into the free GPU
    assert back["j2"]["start"] == 10


def test_one_cell_som_is_exactly_best_fit():
    # With a single cell, every machine is in the one preferred group, so the
    # SOM placer must reproduce plain best-fit job for job.
    rng = __import__("numpy").random.default_rng(1)
    jobs = [ujob(f"j{i}", f"u{i % 7}", int(t), int(g), int(r))
            for i, (t, g, r) in enumerate(zip(sorted(rng.integers(0, 5000, 300)),
                                              rng.choice([1, 1, 1, 2, 4, 8], 300),
                                              rng.integers(10, 2000, 300)))]
    machines = {f"m{i}": size for i, size in enumerate([2, 4, 8, 8, 8, 8])}
    plain = simulate(jobs, machines, locality=True, fit="best_fit")
    som = simulate(jobs, machines, fit="som", som_size=1)
    assert plain == som
