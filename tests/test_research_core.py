import numpy as np
import pytest

from backtest.metrics import deflated_sharpe, expected_max_sharpe
from backtest.simple import round_trip_cost, sequential_trades
from features.cv import purged_kfold_indices


def test_purged_kfold_has_no_overlap_and_respects_embargo():
    t0 = np.arange(100)
    t1 = t0 + 5
    embargo = 3
    for train, test in purged_kfold_indices(t0, t1, n_splits=5, embargo=embargo):
        lo, hi = t0[test].min(), t1[test].max()
        assert not set(train) & set(test)
        assert not ((t0[train] <= hi) & (t1[train] >= lo)).any()  # no label overlaps test span
        assert not ((t0[train] > hi) & (t0[train] <= hi + embargo)).any()  # embargo honoured
        assert len(train) > 0


def test_purged_kfold_without_overlap_keeps_everything_else():
    t = np.arange(50)
    for train, test in purged_kfold_indices(t, t, n_splits=5, embargo=0):
        assert len(train) + len(test) == 50


def test_sequential_trades_skips_overlapping_signals():
    k, gross, net = sequential_trades(
        t0_pos=[0, 1, 3], t1_pos=[3, 4, 6], side=[1, 1, -1], ret=[0.02, 0.03, -0.01], cost=0.001)
    assert k.tolist() == [0, 2]  # signal at t0=1 arrives while position open; t0=3 may re-enter
    assert np.allclose(gross, [0.02, 0.01])
    assert np.allclose(net, [0.019, 0.009])


def test_cost_model():
    assert round_trip_cost(10, 2) == pytest.approx(0.0024)


def test_deflated_sharpe_penalises_more_trials():
    r = np.random.default_rng(0).normal(0.002, 0.01, 400)
    one = deflated_sharpe(r, n_trials=1)
    many = deflated_sharpe(r, n_trials=200, sr_var=0.01)
    assert one > many
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(200, 0.01) > expected_max_sharpe(10, 0.01)


def test_deflated_sharpe_of_zero_mean_is_about_half():
    r = np.random.default_rng(1).normal(0.0, 0.01, 5000)
    r = r - r.mean()
    assert deflated_sharpe(r, n_trials=1) == pytest.approx(0.5, abs=0.01)


def test_baseline_pipeline_smoke():
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    import argparse

    from research.run_baseline import run
    from research.synth import make_bars
    args = argparse.Namespace(horizon=10, pt=3.0, sl=3.0, vol_span=20, splits=4, min_conf=0.03,
                              fee_bps=10.0, slippage_bps=2.0, n_null=2, seed=0)
    real, nulls, net, n_labels = run(make_bars(1200, 0.3, seed=3), args, "smoke")
    assert n_labels > 1000 and len(nulls) == 2
    assert 0.3 < real["auc"] < 0.9 and real["n_trades"] > 20 and np.isfinite(net).all()