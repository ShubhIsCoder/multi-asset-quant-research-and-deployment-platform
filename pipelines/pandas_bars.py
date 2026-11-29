"""Streaming dollar-bar builder in pandas, for history files too big to hold in memory.

Same definition as pipelines.gold_dollar_bars.build_bars (checked by a parity test): a bar closes
when cumulative price*qty crosses a multiple of the threshold. Feed trades in order, in chunks;
the open (unclosed) bar is carried between chunks and only closed bars are returned.
"""
import numpy as np
import pandas as pd

BAR_VERSION = "v1"
OUT_COLUMNS = [
    "symbol", "bar_id", "threshold", "open", "high", "low", "close", "volume", "dollar_volume",
    "taker_buy_volume", "n_trades", "bar_start", "bar_end", "known_time", "vwap", "bar_version",
    "known_time_source",
]
_AGG = dict(
    open=("price", "first"), high=("price", "max"), low=("price", "min"),
    close=("price", "last"), volume=("qty", "sum"), dollar_volume=("dollars", "sum"),
    taker_buy_volume=("taker", "sum"), n_trades=("price", "size"),
    bar_start=("time", "min"), bar_end=("time", "max"), close_cum=("cum_after", "max"),
)


class BarBuilder:
    def __init__(self, symbol: str, threshold: float, latency_ms: float = 250.0):
        if not threshold > 0:
            raise ValueError("threshold must be positive")
        self.symbol, self.threshold = symbol, float(threshold)
        self.latency = pd.Timedelta(milliseconds=latency_ms)
        self.cum = 0.0
        self.carry: pd.DataFrame | None = None  # the single open bar, as a one-row frame

    def update(self, trades: pd.DataFrame) -> pd.DataFrame:
        """trades: columns price, qty, time (datetime64), is_buyer_maker; in trade order."""
        if trades.empty:
            return self._finish(pd.DataFrame(columns=[*_AGG, "bid", "close_cum"]))
        price = trades["price"].to_numpy(dtype=float)
        qty = trades["qty"].to_numpy(dtype=float)
        dollars = price * qty
        cum_after = self.cum + np.cumsum(dollars)
        cum_before = np.concatenate([[self.cum], cum_after[:-1]])
        self.cum = float(cum_after[-1])
        work = pd.DataFrame({
            "bid": np.floor(cum_before / self.threshold).astype("int64"),
            "price": price, "qty": qty, "dollars": dollars,
            "taker": np.where(~trades["is_buyer_maker"].to_numpy(dtype=bool), qty, 0.0),
            "time": trades["time"].to_numpy(), "cum_after": cum_after,
        })
        agg = work.groupby("bid", sort=True).agg(**_AGG).reset_index()
        if self.carry is not None:
            agg = self._merge_carry(agg)
        closed_mask = agg["close_cum"] >= (agg["bid"] + 1) * self.threshold
        open_bars = agg[~closed_mask]
        self.carry = open_bars.iloc[[-1]] if len(open_bars) else None
        return self._finish(agg[closed_mask])

    def _merge_carry(self, agg: pd.DataFrame) -> pd.DataFrame:
        c = self.carry.iloc[0]
        i = agg.index[0]
        if agg.at[i, "bid"] != c["bid"]:
            raise RuntimeError("open bar was not continued by the next trade; input out of order?")
        agg = agg.copy()
        agg.loc[i, "open"] = c["open"]
        agg.loc[i, "high"] = max(c["high"], agg.at[i, "high"])
        agg.loc[i, "low"] = min(c["low"], agg.at[i, "low"])
        for col in ("volume", "dollar_volume", "taker_buy_volume", "n_trades"):
            agg.loc[i, col] = c[col] + agg.at[i, col]
        agg.loc[i, "bar_start"] = c["bar_start"]
        return agg

    def _finish(self, closed: pd.DataFrame) -> pd.DataFrame:
        out = closed.drop(columns="close_cum").rename(columns={"bid": "bar_id"}).copy()
        out["n_trades"] = out["n_trades"].astype("int64")
        out["vwap"] = out["dollar_volume"] / out["volume"]
        out["symbol"] = self.symbol
        out["threshold"] = self.threshold
        out["known_time"] = out["bar_end"] + self.latency  # modeled: no ingest time in history
        out["bar_version"] = BAR_VERSION
        out["known_time_source"] = "modeled"
        return out[OUT_COLUMNS].reset_index(drop=True)

    @property
    def open_bar_pending(self) -> bool:
        return self.carry is not None