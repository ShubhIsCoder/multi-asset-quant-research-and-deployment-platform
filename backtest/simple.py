"""Label-level backtest: one position at a time, costs charged per round trip."""
import numpy as np


def sequential_trades(t0_pos, t1_pos, side, ret, cost: float):
    """Walk signals in time order; skip any signal that arrives while a position is open.

    Entry at the close of bar t0, exit at the close of bar t1 (log return `ret`).
    Returns (taken_indices, gross_returns, net_returns). `cost` is a round-trip log-return cost.
    """
    t0, t1 = np.asarray(t0_pos), np.asarray(t1_pos)
    side, ret = np.asarray(side), np.asarray(ret)
    exit_pos, taken = -1, []
    for k in np.argsort(t0, kind="stable"):
        if side[k] == 0 or t0[k] < exit_pos:
            continue
        taken.append(k)
        exit_pos = t1[k]
    k = np.asarray(taken, dtype=int)
    gross = side[k] * ret[k]
    return k, gross, gross - cost


def round_trip_cost(fee_bps: float = 10.0, slippage_bps: float = 2.0) -> float:
    return 2 * (fee_bps + slippage_bps) / 1e4