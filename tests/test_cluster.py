"""Tests for sim/cluster.py, using tiny made-up clusters."""

from sim.cluster import Cluster


def test_new_cluster_is_all_free():
    cluster = Cluster({"a": 2, "b": 8})
    assert cluster.total_free() == 10


def test_small_job_goes_to_machine_with_most_free_gpus():
    cluster = Cluster({"a": 2, "b": 8})
    assert cluster.place(1) == {"b": 1}
    assert cluster.free == {"a": 2, "b": 7}


def test_job_that_fits_on_one_machine_is_not_split():
    cluster = Cluster({"a": 8, "b": 8})
    assert cluster.place(8) == {"a": 8}


def test_big_job_spans_machines_emptiest_first():
    cluster = Cluster({"a": 8, "b": 2, "c": 4})
    assert cluster.place(12) == {"a": 8, "c": 4}
    assert cluster.free == {"a": 0, "b": 2, "c": 0}


def test_not_enough_free_gpus_returns_none_and_changes_nothing():
    cluster = Cluster({"a": 2, "b": 2})
    assert cluster.place(5) is None
    assert cluster.free == {"a": 2, "b": 2}


def test_release_gives_the_gpus_back():
    cluster = Cluster({"a": 8, "b": 8})
    placement = cluster.place(12)
    cluster.release(placement)
    assert cluster.free == {"a": 8, "b": 8}


def test_ties_are_broken_by_machine_name():
    cluster = Cluster({"b": 8, "a": 8})
    assert cluster.place(1) == {"a": 1}


def test_without_locality_a_small_job_is_split_over_fragments():
    cluster = Cluster({"a": 4, "b": 4})
    cluster.place(3)   # a: 1 free
    cluster.place(3)   # b: 1 free
    assert cluster.place(2) == {"a": 1, "b": 1}


def test_with_locality_a_small_job_waits_instead_of_splitting():
    cluster = Cluster({"a": 4, "b": 4}, locality=True)
    cluster.place(3)
    cluster.place(3)
    assert cluster.place(2) is None            # 2 GPUs free in total, but not on one machine
    assert cluster.free == {"a": 1, "b": 1}    # nothing changed


def test_with_locality_a_job_bigger_than_any_machine_is_still_split():
    cluster = Cluster({"a": 8, "b": 8}, locality=True)
    assert cluster.place(12) == {"a": 8, "b": 4}


def test_best_fit_packs_onto_the_fullest_machine_that_has_room():
    cluster = Cluster({"a": 8, "b": 8, "c": 2}, locality=True, fit="best_fit")
    assert cluster.place(1) == {"c": 1}        # c has the fewest free GPUs that fit
    assert cluster.place(1) == {"c": 1}
    assert cluster.place(1) == {"a": 1}        # c is full; a and b tie, name breaks it
    assert cluster.place(8) == {"b": 8}        # a whole machine is still free


def test_least_loaded_spreads_and_blocks_a_whole_machine_job():
    cluster = Cluster({"a": 8, "b": 8}, locality=True, fit="least_loaded")
    assert cluster.place(1) == {"a": 1}
    assert cluster.place(1) == {"b": 1}        # spreads to the emptiest machine
    assert cluster.place(8) is None            # no machine has 8 free any more


def test_random_sampling_only_sees_the_machines_it_probes():
    # 9 of 10 machines are full; only m9 has room. With 2 probes, a job starts
    # only when m9 is probed, so some attempts fail although m9 has room.
    machines = {f"m{i}": 8 for i in range(10)}
    cluster = Cluster(machines, fit="random", seed=0)
    for i in range(9):
        cluster.free[f"m{i}"] = 0
    outcomes = [cluster.place(1) for _ in range(20)]
    assert None in outcomes
    assert {"m9": 1} in outcomes
