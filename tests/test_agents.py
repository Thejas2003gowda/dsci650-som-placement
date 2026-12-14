"""Tests for sim/agents.py, checked by hand."""

import numpy as np
import pytest

from sim.agents import (
    HIST_EDGES,
    SIZES,
    TAIL,
    group_vcs,
    next_window,
    plan_transfers,
    run_local,
    size_group,
    split_machines,
)
from sim.simulator import simulate


def vjob(name, vc, user, arrival, gpus, runtime):
    return {"job_id": name, "vc": vc, "user": user, "arrival": arrival, "num_gpus": gpus, "runtime": runtime}


def random_trace(n=300, seed=1, vcs=("a", "b", "c", "d")):
    rng = np.random.default_rng(seed)
    times = sorted(rng.integers(0, 20000, n))
    sizes = rng.choice([1, 1, 1, 2, 4, 8], n)
    runs = rng.integers(10, 3000, n)
    return [vjob(f"j{i}", vcs[i % len(vcs)], f"u{i % 9}", int(t), int(g), int(r))
            for i, (t, g, r) in enumerate(zip(times, sizes, runs))]


MACHINES = {f"m{i}": size for i, size in enumerate([2, 2, 4, 8, 8, 8, 8, 8])}


def test_group_vcs_largest_first_to_least_loaded():
    jobs = [vjob(str(i), vc, "u", 0, 1, 1) for i, vc in enumerate("aaaaabbbcc d")]
    # Job counts: a 5, b 3, c 2, " " 1, d 1. a -> agent 0 (loads 5, 0); b -> 1 (5, 3);
    # c -> 1 (5, 5); " " -> tie, lowest index 0 (6, 5); d -> 1 (6, 6).
    owner = group_vcs(jobs, 2)
    assert owner["a"] == 0 and owner["b"] == 1 and owner["c"] == 1
    assert owner[" "] == 0 and owner["d"] == 1


def test_split_machines_deals_round_robin_across_sizes():
    # Five 8-GPU machines -> agents 0,1,0,1,0; the 4-GPU one -> 1; two 2-GPU -> 0, 1: 26 vs 22 GPUs.
    for seed in (0, 1, 2):
        parts = split_machines(MACHINES, 2, seed)
        assert sorted(parts[0].values()) == [2, 8, 8, 8]
        assert sorted(parts[1].values()) == [2, 4, 8, 8]
        assert set(parts[0]) | set(parts[1]) == set(MACHINES)
    assert split_machines(MACHINES, 2, 1) == split_machines(MACHINES, 2, 1)     # same seed, same split
    assert split_machines(MACHINES, 2, 1) != split_machines(MACHINES, 2, 2)     # other seed, other machines


def summary_row(head, idle, owned, front=0, pending=0, next_event=0.0, need=0.0):
    return np.array(list(head) + list(idle) + list(owned) + [front, pending, next_event, need], dtype=float)


def test_plan_moves_idle_machines_toward_the_agent_that_needs_them():
    # Agent 0 needs 16 GPUs, agent 1 needs 0. Cluster: 2 x 8-GPU machines, one each, both idle.
    rows = np.stack([
        summary_row([1.0], idle=[0, 0, 1], owned=[0, 0, 1], need=16),
        summary_row([1.0], idle=[0, 0, 1], owned=[0, 0, 1], need=0),
    ])
    assert rows.shape[1] == 1 + TAIL
    assert plan_transfers(rows, "demand", {2: 0, 4: 0, 8: 2}) == [(1, 0, 8, 1)]


def test_plan_never_moves_a_busy_machine():
    rows = np.stack([
        summary_row([1.0], idle=[0, 0, 0], owned=[0, 0, 1], need=16),
        summary_row([1.0], idle=[0, 0, 0], owned=[0, 0, 1], need=0),   # its machine is busy
    ])
    assert plan_transfers(rows, "demand", {2: 0, 4: 0, 8: 2}) == []


def test_size_groups():
    assert [size_group(g) for g in (1, 2, 4, 5, 8, 16, 64)] == [0, 1, 1, 2, 2, 3, 3]


# Two agents that each need 16 GPUs. Cluster: four 4-GPU machines (all idle, owned by
# agent 0) and two 8-GPU machines (both idle, owned by agent 1). Sizes in order (2, 4, 8).
CLUSTER = {2: 0, 4: 4, 8: 2}
IDLE0 = dict(idle=[0, 4, 0], owned=[0, 4, 0], need=16)
IDLE1 = dict(idle=[0, 0, 2], owned=[0, 0, 2], need=16)


def test_demand_splits_the_8gpu_machines_evenly():
    # Budgets 16 and 16. Machines are dealt biggest first to the agent furthest below
    # its budget (ties: lowest index): 8 -> 0, 8 -> 1, then 4 -> 0, 1, 0, 1.
    # Agent 0 gives two 4-GPU machines, agent 1 gives one 8-GPU machine.
    rows = np.stack([summary_row([1.0], **IDLE0), summary_row([1.0], **IDLE1)])
    assert plan_transfers(rows, "demand", CLUSTER) == [(0, 1, 4, 2), (1, 0, 8, 1)]


def test_hist_gives_the_8gpu_machines_to_the_agent_with_big_jobs():
    # Agent 0's recent demand is all 5-8 GPU jobs, agent 1's all 1-GPU jobs.
    # Agent 0 wants floor(16 x 1.0 / 8) = 2 machines of 8 GPUs; agent 1 wants none,
    # so it gets the four 4-GPU machines instead.
    groups = len(HIST_EDGES) + 1
    rows = np.stack([summary_row([0, 0, 10.0, 0], **IDLE0), summary_row([10.0, 0, 0, 0], **IDLE1)])
    assert rows.shape[1] == groups + TAIL
    assert plan_transfers(rows, "hist", CLUSTER) == [(0, 1, 4, 4), (1, 0, 8, 2)]


def test_hist_without_big_jobs_plans_like_demand():
    rows = np.stack([summary_row([3.0, 1.0, 0, 0], **IDLE0), summary_row([10.0, 0, 0, 0], **IDLE1)])
    assert plan_transfers(rows, "hist", CLUSTER) == [(0, 1, 4, 2), (1, 0, 8, 1)]


def test_next_window_skips_empty_windows():
    assert next_window(120, 1000, 60, pending=5) == 960     # jump to the window holding t=1000
    assert next_window(120, 130, 60, pending=5) == 120      # never go back
    assert next_window(120, float("inf"), 60, pending=0) == float("inf")   # all done
    assert next_window(120, float("inf"), 60, pending=3) == 120             # stuck jobs: keep exchanging


@pytest.mark.parametrize("inside,share", [("best_fit", "demand"), ("best_fit", "hist"), ("som", "som")])
def test_one_agent_is_exactly_the_single_scheduler(inside, share):
    jobs = random_trace()
    results, stats = run_local(jobs, MACHINES, k=1, tau=60, inside=inside, share=share, seed=0, som_size=3)
    if inside == "best_fit":
        expected = simulate(jobs, MACHINES, locality=True, fit="best_fit")
    else:
        expected = simulate(jobs, MACHINES, fit="som", som_size=3, seed=0)
    assert results == expected
    assert stats["machines_moved"] == 0


@pytest.mark.parametrize("inside,share", [("best_fit", "demand"), ("best_fit", "som"), ("best_fit", "hist"),
                                          ("som", "demand"), ("som", "som"), ("som", "hist")])
def test_several_agents_finish_every_job_and_keep_every_machine(inside, share):
    # run_local checks after every exchange that no machine is lost or doubled,
    # and at the end that every job started and finished once.
    jobs = random_trace(n=400, seed=2)
    results, stats = run_local(jobs, MACHINES, k=3, tau=60, inside=inside, share=share, seed=0, som_size=3)
    assert len(results) == len(jobs)
    assert all(r["start"] >= r["arrival"] and r["end"] == r["start"] + j["runtime"] for r, j in zip(results, jobs))
    assert stats["exchanges"] > 0


def test_summary_size_depends_on_the_map_not_the_cluster():
    # H3's point: with share="som" the message size is fixed by the map (m x n x d + m x n),
    # whatever the number of machines.
    jobs = random_trace(n=100, seed=3)
    small = {f"m{i}": 8 for i in range(4)}
    big = {f"m{i}": 8 for i in range(40)}
    _, a = run_local(jobs, small, k=2, tau=60, share="som", som_size=3)
    _, b = run_local(jobs, big, k=2, tau=60, share="som", som_size=3)
    per_exchange = (3 * 3 * 3 + 3 * 3 + TAIL) * 8   # float64 bytes from one other agent
    assert a["summary_bytes"] / a["exchanges"] == per_exchange
    assert b["summary_bytes"] / b["exchanges"] == per_exchange


def test_hist_summary_is_4_numbers_plus_the_tail():
    jobs = random_trace(n=100, seed=3)
    _, stats = run_local(jobs, MACHINES, k=2, tau=60, share="hist")
    assert stats["summary_bytes"] / stats["exchanges"] == (len(HIST_EDGES) + 1 + TAIL) * 8
