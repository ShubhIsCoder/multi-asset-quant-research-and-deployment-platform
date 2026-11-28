import numpy as np
import pandas as pd

from features.bar_features import build_features, frac_diff_ffd
from features.labels import average_uniqueness, bar_volatility, triple_barrier

CLOSE = pd.Series([100, 100.5, 101.5, 100, 98, 98.1, 98.0, 98.05])


def test_triple_barrier_hand_computed():
    out = triple_barrier(CLOSE, pd.Series(0.01, index=CLOSE.index), horizon=3)
    assert len(out) == 5  # last `horizon` bars cannot be labelled
    assert out["label"].tolist() == [1, -1, -1, -1, 0]
    assert out["t1_pos"].tolist() == [2, 4, 3, 4, 7]
    assert out["barrier"].tolist() == ["pt", "sl", "sl", "sl", "vt"]


def test_vertical_sign_option():
    out = triple_barrier(CLOSE, pd.Series(0.01, index=CLOSE.index), horizon=3, vertical="sign")
    assert out["label"].iloc[-1] == 1  # +0.05% at expiry


def test_nan_vol_events_are_dropped():
    vol = pd.Series(0.01, index=CLOSE.index)
    vol.iloc[:2] = np.nan
    assert len(triple_barrier(CLOSE, vol, horizon=3)) == 3


def test_average_uniqueness():
    assert np.allclose(average_uniqueness([0, 2], [1, 3], 4), [1.0, 1.0])
    assert np.allclose(average_uniqueness([0, 1], [2, 3], 4), [2 / 3, 2 / 3])


def test_ffd_d1_equals_diff_and_d0_identity():
    x = pd.Series(np.random.default_rng(0).normal(size=50).cumsum())
    assert np.allclose(frac_diff_ffd(x, 1.0).dropna(), x.diff().dropna())
    assert np.allclose(frac_diff_ffd(x, 0.0), x)


def _synthetic_bars(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.002, n).cumsum())
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n) * 20, unit="s")
    vol = rng.uniform(1, 2, n)
    return pd.DataFrame({
        "close": close, "high": close * 1.001, "low": close * 0.999, "vwap": close * 1.0001,
        "volume": vol, "taker_buy_volume": vol * rng.uniform(0.3, 0.7, n),
        "bar_start": t, "bar_end": t + pd.Timedelta(seconds=15),
    })


def test_features_have_no_lookahead():
    bars = _synthetic_bars()
    full = build_features(bars)
    cut = build_features(bars.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[:200], cut)  # future bars cannot change the past


def test_bar_volatility_is_backward_only():
    close = _synthetic_bars()["close"]
    full, cut = bar_volatility(close), bar_volatility(close.iloc[:150])
    pd.testing.assert_series_equal(full.iloc[:150], cut)