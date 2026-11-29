"""Synthetic dollar-bar frames with a KNOWN answer, to test that the pipeline finds real signal
(rho > 0 gives return autocorrelation) and reports nothing on pure noise (rho = 0)."""
import numpy as np
import pandas as pd


def make_bars(n: int = 4000, rho: float = 0.0, sigma: float = 0.004, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0, sigma, n)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = rho * r[i - 1] + eps[i]
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[100.0], close[:-1]])
    dur = rng.uniform(5, 30, n)
    start = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.cumsum(dur), unit="s")
    end = start + pd.to_timedelta(dur * 0.8, unit="s")
    vol = rng.uniform(1, 2, n)
    noise = np.abs(rng.normal(0, 0.0005, (2, n)))
    return pd.DataFrame({
        "symbol": "SYN", "bar_id": np.arange(n), "open": open_, "close": close,
        "high": np.maximum(open_, close) * (1 + noise[0]),
        "low": np.minimum(open_, close) * (1 - noise[1]),
        "vwap": (open_ + close) / 2, "volume": vol,
        "taker_buy_volume": vol * rng.uniform(0.3, 0.7, n),
        "bar_start": start, "bar_end": end, "known_time": end + pd.Timedelta(seconds=1),
    })