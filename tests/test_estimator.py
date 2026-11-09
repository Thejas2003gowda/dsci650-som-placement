"""Tests for sim/estimator.py, checked by hand."""

from sim.estimator import DEFAULT_SECONDS, RuntimeEstimator


def test_no_history_gives_the_default():
    assert RuntimeEstimator().estimate("u") == DEFAULT_SECONDS


def test_user_mean_of_finished_jobs():
    est = RuntimeEstimator()
    est.observe("u", 100)
    est.observe("u", 300)
    assert est.estimate("u") == 200


def test_new_user_gets_the_mean_of_all_finished_jobs():
    est = RuntimeEstimator()
    est.observe("a", 100)
    est.observe("b", 500)
    assert est.estimate("new") == 300


def test_users_do_not_mix():
    est = RuntimeEstimator()
    est.observe("a", 100)
    est.observe("b", 500)
    assert est.estimate("a") == 100
    assert est.estimate("b") == 500
