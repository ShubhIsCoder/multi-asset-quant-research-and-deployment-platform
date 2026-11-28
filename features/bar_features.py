"""Point-in-time-safe features: the value at row i uses bars 0..i only (backward windows)."""
import numpy as np
import pandas as pd


def frac_diff_ffd(x: pd.Series, d: float, thresh: float = 1e-3, max_width: int = 200) -> pd.Series:
    """Fixed-width-window fractional differentiation (Lopez de Prado). d=1 equals diff()."""
    w = [1.0]
    k = 1
    while k < max_width:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thresh:
            break
        w.append(w_k)
        k += 1
    w = np.asarray(w)
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    if len(vals) >= len(w):
        out[len(w) - 1:] = np.convolve(vals, w, mode="valid")
    return pd.Series(out, index=x.index)


def build_features(bars: pd.DataFrame, d: float = 0.4) -> pd.DataFrame:
    close = bars["close"]
    logp = np.log(close)
    r1 = logp.diff()
    f = pd.DataFrame(index=bars.index)
    f["ret_1"] = r1
    f["ret_5"] = logp.diff(5)
    f["ret_20"] = logp.diff(20)
    f["vol_20"] = r1.rolling(20).std()
    f["vol_ratio"] = r1.rolling(5).std() / f["vol_20"]
    f["buy_ratio"] = bars["taker_buy_volume"] / bars["volume"]
    f["buy_ratio_10"] = f["buy_ratio"].rolling(10).mean()
    f["log_dur"] = np.log1p((bars["bar_end"] - bars["bar_start"]).dt.total_seconds())
    roll = f["log_dur"].rolling(50)
    f["dur_z"] = (f["log_dur"] - roll.mean()) / roll.std()
    f["close_vs_vwap"] = np.log(close / bars["vwap"])
    f["range"] = np.log(bars["high"] / bars["low"])
    f["ffd_logp"] = frac_diff_ffd(logp, d)
    return f.replace([np.inf, -np.inf], np.nan)