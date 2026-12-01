"""Performance and overfitting statistics (Bailey & Lopez de Prado, Deflated Sharpe Ratio)."""
from math import e, sqrt
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER = 0.5772156649015329


def per_trade_sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1))


def expected_max_sharpe(n_trials: int, sr_var: float) -> float:
    """Sharpe you would expect from the best of n_trials pure-noise strategies."""
    if n_trials <= 1:
        return 0.0
    return sqrt(sr_var) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n_trials)
                           + EULER * _N.inv_cdf(1 - 1 / (n_trials * e)))


def deflated_sharpe(returns, n_trials: int, sr_var: float | None = None) -> float:
    """P(true Sharpe > 0) after accounting for n_trials tried. 0.95+ is the usual bar.

    sr_var: variance of Sharpe estimates across the trials you ran; if unknown, falls back to the
    sampling variance of a single estimate, which understates the penalty.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sr = per_trade_sharpe(r)
    if n < 3 or np.isnan(sr):
        return float("nan")
    sd = r.std()
    skew = float(((r - r.mean()) ** 3).mean() / sd**3)
    kurt = float(((r - r.mean()) ** 4).mean() / sd**4)
    if sr_var is None or not np.isfinite(sr_var) or sr_var <= 0:
        sr_var = (1 + 0.5 * sr**2) / n
    sr0 = expected_max_sharpe(n_trials, sr_var)
    denom = sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(_N.cdf((sr - sr0) * sqrt(n - 1) / denom))


def summarize(gross, net, years: float) -> dict:
    net = np.asarray(net, dtype=float)
    n = len(net)
    sr = per_trade_sharpe(net)
    ann = sr * sqrt(n / years) if n > 1 and years > 0 and not np.isnan(sr) else float("nan")
    equity = np.concatenate([[0.0], np.cumsum(net)])  # cumulative log return, trade by trade
    max_dd = float((np.maximum.accumulate(equity) - equity).max()) if n else float("nan")
    return {
        "max_drawdown": max_dd,
        "n_trades": n,
        "hit_rate": float((net > 0).mean()) if n else float("nan"),
        "gross_mean": float(np.mean(gross)) if n else float("nan"),
        "net_mean": float(net.mean()) if n else float("nan"),
        "net_total": float(net.sum()) if n else float("nan"),
        "net_sharpe_trade": sr,
        "net_sharpe_ann": ann,
    }