"""Download Binance SPOT daily trade dumps and stream them straight into dollar bars.

  python -m ingestion.binance_history --symbols BTCUSDT ETHUSDT --start 2025-09-01 --end 2025-11-25

Source: https://data.binance.vision/data/spot/daily/trades/<SYM>/<SYM>-trades-YYYY-MM-DD.zip
(+ a .CHECKSUM file). Columns: id, price, qty, quoteQty, time, isBuyerMaker, isBestMatch; `time`
is milliseconds before 2025-01-01 and microseconds after. Raw trades are never kept: each day is
verified, streamed in chunks, reduced to bars, and the zip is deleted.

Threshold per day = mean dollar volume of the previous `lookback` days / bars_per_day, so it only
uses the past. The first `warmup` days only collect volume and emit no bars. Bars never span a UTC
midnight (the threshold changes), so each day's last unfinished bar is dropped and counted.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines.pandas_bars import BarBuilder

BASE = "https://data.binance.vision/data/spot/daily/trades"
COLS = ["id", "price", "qty", "time", "is_buyer_maker"]
USECOLS = [0, 1, 2, 4, 5]
DTYPES = {"id": "int64", "price": "float64", "qty": "float64", "time": "int64",
          "is_buyer_maker": "bool"}


class NotFound(Exception):
    pass


def day_url(symbol: str, day: date) -> str:
    return f"{BASE}/{symbol}/{symbol}-trades-{day:%Y-%m-%d}.zip"


def parse_checksum(text: str) -> str:
    return text.split()[0].strip().lower()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_datetime(t: np.ndarray) -> pd.DatetimeIndex:
    """Epoch ms (pre-2025) or us (2025+) -> datetime64[us]; 1e14 us=1973, 1e14 ms=year 5138."""
    arr = np.asarray(t, dtype="int64")
    return pd.to_datetime(np.where(arr > 10**14, arr, arr * 1000), unit="us")


def http_fetch(url: str, dest, retries: int = 3, timeout: int = 60) -> None:
    err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "quantlab/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFound(url) from exc
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"download failed after {retries} tries: {url}: {err!r}")


def head_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "quantlab/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0)) or None
    except Exception:
        return None


def read_trades(zip_path, chunksize: int = 500_000):
    """Yield DataFrames (id, price, qty, time[datetime], is_buyer_maker) from a daily zip."""
    with zipfile.ZipFile(zip_path) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first = f.readline()
        has_header = not first.split(b",")[0].strip().isdigit()  # some dumps ship a header row
        with zf.open(name) as f:
            reader = pd.read_csv(f, header=0 if has_header else None, names=COLS,
                                 usecols=USECOLS, dtype=DTYPES, chunksize=chunksize)
            for chunk in reader:
                chunk["time"] = to_datetime(chunk["time"].to_numpy())
                yield chunk


def process_day(zip_path, symbol: str, threshold: float | None, latency_ms: float = 250.0):
    """Stream one day. Returns (bars_df, stats). threshold=None means warmup: stats only."""
    builder = BarBuilder(symbol, threshold, latency_ms) if threshold else None
    st = {"rows": 0, "dollar_volume": 0.0, "first_id": None, "last_id": None,
          "ids_monotonic": True, "bad_rows": 0}
    bars = []
    for chunk in read_trades(zip_path):
        bad = (chunk["price"] <= 0) | (chunk["qty"] <= 0)
        st["bad_rows"] += int(bad.sum())
        chunk = chunk[~bad]
        if chunk.empty:
            continue
        ids = chunk["id"].to_numpy()
        if st["last_id"] is not None and ids[0] < st["last_id"]:
            st["ids_monotonic"] = False
        if len(ids) > 1 and (np.diff(ids) < 0).any():
            st["ids_monotonic"] = False
        st["first_id"] = int(ids[0]) if st["first_id"] is None else st["first_id"]
        st["last_id"] = int(ids[-1])
        st["rows"] += len(chunk)
        st["dollar_volume"] += float((chunk["price"] * chunk["qty"]).sum())
        if builder is not None:
            bars.append(builder.update(chunk))
    expected = (st["last_id"] - st["first_id"] + 1) if st["rows"] else 0
    st["missing_ids"] = max(0, expected - st["rows"])
    st["dropped_partial_bars"] = int(builder is not None and builder.open_bar_pending)
    frame = pd.concat(bars, ignore_index=True) if bars else pd.DataFrame()
    return frame, st


def _load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _save_manifest(path: Path, manifest: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(path)


def _same_threshold(stored, expected) -> bool:
    if stored is None or expected is None:
        return stored is None and expected is None
    return math.isclose(stored, expected, rel_tol=1e-9)


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def run(symbols, start: date, end: date, out_dir="data/history", bars_per_day=100, lookback=14,
        warmup=5, latency_ms=250.0, keep_zips=False, verify=True, fetch=http_fetch, pause=0.0,
        log=print) -> dict:
    out = Path(out_dir)
    problems = []
    for symbol in symbols:
        (out / "bars" / symbol).mkdir(parents=True, exist_ok=True)
        mpath = out / f"manifest_{symbol}.json"
        manifest = _load_manifest(mpath)
        for d in daterange(start, end):
            key = d.isoformat()
            prior = [m["dollar_volume"] for k, m in sorted(manifest.items())
                     if k < key and m.get("status") == "ok"][-lookback:]
            threshold = float(np.mean(prior)) / bars_per_day if len(prior) >= warmup else None
            done = manifest.get(key, {})
            if done.get("status") == "ok":
                if _same_threshold(done.get("threshold"), threshold):
                    continue  # finished with exactly the settings we would use now
                log(f"{symbol} {key}: settings changed since last run, recomputing")
            with tempfile.TemporaryDirectory() as tmp:
                zpath = Path(tmp) / f"{symbol}-{key}.zip"
                try:
                    fetch(day_url(symbol, d), zpath)
                    if verify:
                        cpath = Path(tmp) / "sum.CHECKSUM"
                        fetch(day_url(symbol, d) + ".CHECKSUM", cpath)
                        if sha256_file(zpath) != parse_checksum(cpath.read_text()):
                            raise RuntimeError("checksum mismatch")
                    bars, st = process_day(zpath, symbol, threshold, latency_ms)
                except NotFound:
                    manifest[key] = {"status": "missing"}
                    log(f"{symbol} {key}: not published (skipped)")
                    _save_manifest(mpath, manifest)
                    continue
                except Exception as exc:
                    manifest[key] = {"status": "error", "error": repr(exc)}
                    problems.append((symbol, key, repr(exc)))
                    log(f"{symbol} {key}: ERROR {exc!r}")
                    _save_manifest(mpath, manifest)
                    continue
                if keep_zips:
                    keep = out / "zips" / symbol
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.copy(zpath, keep / zpath.name)
            day_file = out / "bars" / symbol / f"{key}.parquet"
            day_file.unlink(missing_ok=True)  # never leave a stale file from an earlier setting
            if len(bars):
                bars.to_parquet(day_file, index=False)
            manifest[key] = {"status": "ok", "threshold": threshold, "n_bars": len(bars), **st}
            _save_manifest(mpath, manifest)
            log(f"{symbol} {key}: rows={st['rows']:,} bars={len(bars)} "
                f"missing_ids={st['missing_ids']} threshold={threshold}")
            time.sleep(pause)
    return {"problems": problems, "merged": merge(out, symbols)}


def merge(out_dir, symbols) -> dict:
    """Concatenate per-day bar files into one Parquet; bar_id becomes a per-symbol sequence."""
    out = Path(out_dir)
    frames, counts = [], {}
    for symbol in symbols:
        files = sorted((out / "bars" / symbol).glob("*.parquet"))
        if not files:
            continue
        df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        df = df.sort_values("bar_start").reset_index(drop=True)
        df["bar_id"] = np.arange(len(df))
        frames.append(df)
        counts[symbol] = len(df)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(out / "dollar_bars.parquet", index=False)
    return counts


def main() -> None:
    # Files must stay writable for every container: Spark runs as root, Airflow as uid 50000
    # (both in group 0), and the repo is a shared bind mount. 002 => group-writable files.
    os.umask(0o002)
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (first `warmup` days emit no bars)")
    ap.add_argument("--end", help="YYYY-MM-DD, default = two days ago (UTC)")
    ap.add_argument("--out", default="data/history")
    ap.add_argument("--bars-per-day", type=int, default=100)
    ap.add_argument("--lookback", type=int, default=14)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--latency-ms", type=float, default=250.0)
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip checksum verification")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds between days")
    ap.add_argument("--dry-run", action="store_true", help="HEAD each file and print total size")
    a = ap.parse_args()
    start = date.fromisoformat(a.start)
    end = (date.fromisoformat(a.end) if a.end
           else datetime.now(timezone.utc).date() - timedelta(days=2))
    if end < start:
        raise SystemExit("--end is before --start")
    if a.dry_run:
        total = 0
        for s in a.symbols:
            sizes = [head_size(day_url(s, d)) for d in daterange(start, end)]
            known = [x for x in sizes if x]
            print(f"{s}: {len(known)}/{len(sizes)} files found, {sum(known)/1e6:,.0f} MB")
            total += sum(known)
        print(f"TOTAL download: {total/1e6:,.0f} MB (zips are deleted after processing)")
        return
    res = run(a.symbols, start, end, a.out, a.bars_per_day, a.lookback, a.warmup, a.latency_ms,
              a.keep_zips, not a.no_verify, pause=a.pause)
    print(f"merged bars: {res['merged']}  -> {a.out}/dollar_bars.parquet")
    if res["problems"]:
        raise SystemExit(f"{len(res['problems'])} day(s) failed; re-run to retry them")


if __name__ == "__main__":
    main()