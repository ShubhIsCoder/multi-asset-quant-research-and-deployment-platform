"""Data-quality gate for downloaded history: stop the pipeline before bad data reaches training."""
import json
from pathlib import Path

import pandas as pd


def check_history(out_dir="data/history", symbols=("BTCUSDT", "ETHUSDT"), min_bars=1000,
                  max_bad_row_frac=1e-4, max_missing_id_frac=1e-3) -> list[str]:
    """Return a list of problems (empty list = pass)."""
    out, problems = Path(out_dir), []
    bars_path = out / "dollar_bars.parquet"
    bars = pd.read_parquet(bars_path) if bars_path.exists() else None
    if bars is None:
        return [f"{bars_path} does not exist"]
    for s in symbols:
        mpath = out / f"manifest_{s}.json"
        if not mpath.exists():
            problems.append(f"{s}: no manifest")
            continue
        days = json.loads(mpath.read_text())
        errors = [k for k, v in days.items() if v.get("status") == "error"]
        if errors:
            problems.append(f"{s}: {len(errors)} day(s) failed to process, e.g. {errors[:3]}")
        ok = [v for v in days.values() if v.get("status") == "ok"]
        rows = sum(v["rows"] for v in ok) or 1
        if any(not v["ids_monotonic"] for v in ok):
            problems.append(f"{s}: trade ids not monotonic on some day")
        if sum(v["bad_rows"] for v in ok) / rows > max_bad_row_frac:
            problems.append(f"{s}: too many non-positive price/qty rows")
        if sum(v["missing_ids"] for v in ok) / rows > max_missing_id_frac:
            problems.append(f"{s}: too many missing trade ids")
        b = bars[bars["symbol"] == s]
        if len(b) < min_bars:
            problems.append(f"{s}: only {len(b)} bars (< {min_bars})")
        if len(b):
            if not (b["known_time"] >= b["bar_end"]).all():
                problems.append(f"{s}: known_time earlier than bar_end (point-in-time violation)")
            if not b["bar_start"].is_monotonic_increasing:
                problems.append(f"{s}: bars not in time order")
            if not (b["high"] >= b[["open", "close"]].max(axis=1)).all():
                problems.append(f"{s}: inconsistent OHLC")
    return problems