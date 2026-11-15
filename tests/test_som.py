"""Tests for sim/som.py and sim/som_placement.py, checked by hand."""

import numpy as np
import pytest

from sim.estimator import RuntimeEstimator
from sim.som import SOM
from sim.som_placement import SizeRulePlacer, SomPlacer, features


def test_bmu_is_the_closest_cell():
    som = SOM(1, 3, dim=2)
    som.weights = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    assert som.bmu(np.array([0.6, 0.4])) == 1
    assert som.bmu(np.array([0.9, 1.0])) == 2


def test_update_moves_the_bmu_most_and_far_cells_least():
    som = SOM(1, 5, dim=1)
    som.weights = np.zeros((5, 1))
    cell = som.update(np.array([1.0]))
    assert cell == 0                                  # all equal: lowest index wins
    moved = som.weights[:, 0]
    assert moved[0] > moved[1] > moved[2] > moved[3] > moved[4] > 0
    # First step: rate 0.5, h = 1 at the BMU, so it moves half way.
    assert moved[0] == pytest.approx(0.5)


def test_rate_and_radius_shrink_then_stay():
    som = SOM(4, 4, dim=1, decay_steps=10)
    start = som.schedule()
    som.steps = 10
    end = som.schedule()
    som.steps = 1000
    assert som.schedule() == end
    assert end[0] == pytest.approx(0.01) and end[1] == pytest.approx(0.5)
    assert start[0] > end[0] and start[1] > end[1]


def test_cells_by_distance_on_the_grid():
    som = SOM(3, 3, dim=1)
    order = som.cells_by_distance(4)                  # centre of a 3 x 3 grid
    assert order[0] == 4
    assert set(order[1:5]) == {1, 3, 5, 7}            # the 4 direct neighbours come next


def test_features_are_scaled_to_0_1():
    assert features(1, 1, 1).tolist() == [0.0, 0.0, 0.0]
    assert features(128, 10 ** 7, 128).tolist() == [1.0, 1.0, 1.0]
    assert features(8, 10 ** 9, 2)[1] == 1.0          # clipped


def test_size_rule_groups():
    placer = SizeRulePlacer({"a": 8})
    groups = [placer.assign({"num_gpus": g}, 0) for g in (1, 2, 4, 5, 8, 9, 128)]
    assert groups == [0, 1, 1, 2, 2, 3, 3]


def test_machines_are_shared_by_demand_small_machines_to_small_jobs():
    # 2 small machines (2 GPUs) and 2 big ones (8 GPUs) = 20 GPUs.
    # 1-GPU cell has 20% of demand -> first 4 GPUs (the two 2-GPU machines);
    # 5-8 GPU cell has 80% -> the two 8-GPU machines.
    placer = SizeRulePlacer({"s1": 2, "s2": 2, "b1": 8, "b2": 8})
    placer.demand = np.array([0.2, 0.0, 0.8, 0.0])
    placer.rebalance()
    assert placer.owned == [["s1", "s2"], [], ["b1", "b2"], []]


def test_preference_starts_with_own_cell_then_nearest():
    placer = SizeRulePlacer({"s1": 2, "s2": 2, "b1": 8, "b2": 8})
    placer.demand = np.array([0.2, 0.0, 0.8, 0.0])
    placer.rebalance()
    placer.cell_of_job[7] = 2
    assert placer.preference(7) == [["b1", "b2"], ["s1", "s2"]]


def test_som_placer_learns_on_arrival_and_tracks_demand():
    placer = SomPlacer({"a": 8, "b": 8}, rows=2, cols=2, seed=0)
    est = RuntimeEstimator()
    before = placer.demand.copy()
    placer.on_arrival(0, {"num_gpus": 4, "user": "u"}, est)
    cell = placer.cell_of_job[0]
    assert placer.som.steps == 1
    assert placer.demand[cell] - before[cell] == 4 * est.estimate("u")
    assert placer.user_gpus["u"] == (4, 1)
