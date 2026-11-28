"""Triple-barrier labels and overlap weights for ONE symbol's dollar bars (sorted by bar_id).

Decision point = the close of bar i (usable once now >= bars.known_time[i]).
Barriers are checked on bar CLOSES (no intrabar high/low) to avoid ambiguous ordering.
`t1_pos` / `t1_known_time` say when the label became knowable: CV must purge on them.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def bar_volatility(close: pd.Series, span: int = 50) -> pd.Series:
    """EWM std of 1-bar log returns; NaN until `span` bars exist. Uses only past bars."""
    return np.log(close).diff().ewm(span=span, min_periods=span).std()


def triple_barrier(
    close: pd.Series,
    vol: pd.Series,
    horizon: int = 20,
    pt: float = 1.0,
    sl: float = 1.0,
    vertical: str = "zero",
    chunk: int = 50_000,
) -> pd.DataFrame:
    """Label each bar by the first barrier touched within `horizon` bars.

    Upper = +pt*vol, lower = -sl*vol (log-return units), vertical = horizon bars later.
    vertical="zero" labels vertical touches 0; "sign" uses the sign of the return at expiry.
    The last `horizon` bars get no label (their future is not known yet).
    """
    if vertical not in ("zero", "sign"):
        raise ValueError("vertical must be 'zero' or 'sign'")
    logp = np.log(close.to_numpy(dtype=float))
    n = len(logp)
    n_events = n - horizon
    cols = ["t0_pos", "t1_pos", "ret", "label", "barrier", "trgt"]
    if n_events <= 0:
        return pd.DataFrame(columns=cols)

    vol_arr = vol.to_numpy(dtype=float)[:n_events]
    windows = sliding_window_view(logp, horizon + 1)  # (n_events, horizon+1)
    t1 = np.empty(n_events, dtype=np.int64)
    ret = np.empty(n_events)
    label = np.empty(n_events, dtype=np.int8)
    kind = np.empty(n_events, dtype=object)

    for s in range(0, n_events, chunk):
        e = min(s + chunk, n_events)
        w = windows[s:e]
        path = w[:, 1:] - w[:, [0]]  # return after +1..+horizon bars
        v = vol_arr[s:e, None]
        up, dn = path >= pt * v, path <= -sl * v  # NaN vol -> False, handled by mask below
        hit = up | dn
        any_hit = hit.any(axis=1)
        first = np.where(any_hit, hit.argmax(axis=1), horizon - 1)
        rows = np.arange(e - s)
        r_at = path[rows, first]
        is_up = up[rows, first]
        vert = np.sign(r_at).astype(np.int8) if vertical == "sign" else 0
        label[s:e] = np.where(any_hit, np.where(is_up, 1, -1), vert)
        kind[s:e] = np.where(any_hit, np.where(is_up, "pt", "sl"), "vt")
        t1[s:e] = np.arange(s, e) + 1 + first
        ret[s:e] = r_at

    valid = np.isfinite(vol_arr) & (vol_arr > 0)
    out = pd.DataFrame(
        {"t0_pos": np.arange(n_events), "t1_pos": t1, "ret": ret, "label": label,
         "barrier": kind, "trgt": vol_arr},
        index=close.index[:n_events],
    )
    return out[valid]


def attach_times(labels: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Add wall-clock columns so CV can purge/embargo by time and respect PIT."""
    out = labels.copy()
    out["t0_end"] = bars["bar_end"].to_numpy()[out["t0_pos"].to_numpy()]
    out["t1_end"] = bars["bar_end"].to_numpy()[out["t1_pos"].to_numpy()]
    out["t1_known_time"] = bars["known_time"].to_numpy()[out["t1_pos"].to_numpy()]
    return out


def average_uniqueness(t0_pos, t1_pos, n_bars: int) -> np.ndarray:
    """Mean of 1/concurrency over each label's life. Overlapping labels share information,
    so use this (or its product with |ret|) as sample weight."""
    t0, t1 = np.asarray(t0_pos), np.asarray(t1_pos)
    diff = np.zeros(n_bars + 1)
    np.add.at(diff, t0, 1)
    np.add.at(diff, t1 + 1, -1)
    conc = np.cumsum(diff)[:n_bars]
    inv = np.divide(1.0, conc, out=np.zeros(n_bars), where=conc > 0)
    prefix = np.concatenate([[0.0], np.cumsum(inv)])
    return (prefix[t1 + 1] - prefix[t0]) / (t1 - t0 + 1)