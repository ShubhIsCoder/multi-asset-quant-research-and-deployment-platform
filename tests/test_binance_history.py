import hashlib
import io
import json
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from ingestion import binance_history as bh
from pipelines.pandas_bars import BarBuilder


def _trades(n=3000, seed=0, start_id=1000, t0_ms=1_735_689_600_000, micro=False):
    rng = np.random.default_rng(seed)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    t = t0_ms + np.cumsum(rng.integers(1, 40, n))
    return pd.DataFrame({
        "id": start_id + np.arange(n), "price": price, "qty": rng.uniform(0.01, 2.0, n),
        "time": t * 1000 if micro else t, "is_buyer_maker": rng.random(n) < 0.5})


def _zip_bytes(df, header=False):
    csv = df.assign(quote=df.price * df.qty, best=True)[
        ["id", "price", "qty", "quote", "time", "is_buyer_maker", "best"]]
    text = csv.to_csv(index=False, header=header)
    if header:
        text = text.replace("quote", "quoteQty")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", text)
    return buf.getvalue()


def test_url_and_checksum_parsing():
    assert bh.day_url("BTCUSDT", date(2025, 1, 2)) == (
        "https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2025-01-02.zip")
    assert bh.parse_checksum("ABCDEF  BTCUSDT-trades-2025-01-02.zip\n") == "abcdef"


def test_ms_and_us_timestamps_agree():
    ms, us = 1_735_689_600_123, 1_735_689_600_123_000
    a, b = bh.to_datetime(np.array([ms]))[0], bh.to_datetime(np.array([us]))[0]
    assert a == b == pd.Timestamp("2025-01-01 00:00:00.123")


@pytest.mark.parametrize("header", [False, True])
@pytest.mark.parametrize("micro", [False, True])
def test_read_trades_handles_header_and_units(tmp_path, header, micro):
    df = _trades(500, micro=micro)
    p = tmp_path / "d.zip"
    p.write_bytes(_zip_bytes(df, header=header))
    got = pd.concat(bh.read_trades(p, chunksize=120), ignore_index=True)
    assert len(got) == 500 and got["id"].iloc[0] == 1000
    assert got["is_buyer_maker"].dtype == bool
    assert got["time"].iloc[0] == pd.Timestamp("2025-01-01") + pd.Timedelta(
        milliseconds=int(df["time"].iloc[0] // (1000 if micro else 1) - 1_735_689_600_000))


def test_bar_builder_hand_case():
    prices = [300.0, 500.0, 400.0, 600.0, 500.0, 100.0]
    t = pd.date_range("2026-01-01", periods=6, freq="s")
    df = pd.DataFrame({"price": prices, "qty": 1.0, "time": t,
                       "is_buyer_maker": [True, False] * 3})
    bars = BarBuilder("X", 1000.0).update(df)
    assert len(bars) == 2
    b0, b1 = bars.iloc[0], bars.iloc[1]
    assert (b0.open, b0.high, b0.low, b0.close, b0.n_trades) == (300, 500, 300, 400, 3)
    assert (b1.open, b1.close, b1.n_trades, b1.dollar_volume) == (600, 500, 2, 1100)
    assert b0.known_time_source == "modeled" and b0.known_time > b0.bar_end


def test_bar_builder_is_chunk_invariant():
    df = _trades(6000, seed=3)
    df["time"] = bh.to_datetime(df["time"].to_numpy())
    thr = float((df.price * df.qty).sum() / 59.5)  # not an exact tie at the end
    whole = BarBuilder("X", thr).update(df)
    b = BarBuilder("X", thr)
    chunked = pd.concat([b.update(df.iloc[i:i + 317]) for i in range(0, len(df), 317)],
                        ignore_index=True)
    assert len(whole) > 40
    pd.testing.assert_frame_equal(whole, chunked)


def _fake_fetcher(days_missing=(), calls=None):
    cache = {}

    def content(url):
        if url not in cache:
            day = url.split("-trades-")[1][:10]
            seed = int(day.replace("-", "")) % 10_000
            t0 = int(datetime.fromisoformat(day).timestamp() * 1000)
            cache[url] = _zip_bytes(_trades(3000, seed=seed, micro=True, t0_ms=t0))
        return cache[url]

    def fetch(url, dest):
        if calls is not None:
            calls.append(url)
        base = url[:-9] if url.endswith(".CHECKSUM") else url
        if any(d in base for d in days_missing):
            raise bh.NotFound(url)
        data = content(base)
        if url.endswith(".CHECKSUM"):
            open(dest, "w").write(f"{hashlib.sha256(data).hexdigest()}  file.zip\n")
        else:
            open(dest, "wb").write(data)
    return fetch


def test_run_warmup_threshold_resume_and_missing_day(tmp_path):
    kw = dict(out_dir=tmp_path, bars_per_day=20, lookback=2, warmup=2, log=lambda *_: None)
    res = bh.run(["TESTUSDT"], date(2025, 3, 1), date(2025, 3, 6),
                 fetch=_fake_fetcher(days_missing=("2025-03-05",)), **kw)
    m = json.loads((tmp_path / "manifest_TESTUSDT.json").read_text())
    assert m["2025-03-01"]["threshold"] is None and m["2025-03-02"]["threshold"] is None
    expect = (m["2025-03-01"]["dollar_volume"] + m["2025-03-02"]["dollar_volume"]) / 2 / 20
    assert m["2025-03-03"]["threshold"] == pytest.approx(expect)  # past days only
    assert m["2025-03-05"]["status"] == "missing"
    bars = pd.read_parquet(tmp_path / "dollar_bars.parquet")
    assert res["merged"]["TESTUSDT"] == len(bars) > 40
    assert bars["bar_id"].tolist() == list(range(len(bars)))
    assert (bars["known_time"] >= bars["bar_end"]).all()
    assert bars["bar_start"].is_monotonic_increasing

    calls = []  # resume: finished days are not re-downloaded; only the missing day is retried
    bh.run(["TESTUSDT"], date(2025, 3, 1), date(2025, 3, 6),
           fetch=_fake_fetcher(calls=calls), **kw)
    # day 5 is fetched now; day 6 is recomputed because its trailing window now includes day 5
    assert calls and all(("2025-03-05" in c or "2025-03-06" in c) for c in calls)
    again = json.loads((tmp_path / "manifest_TESTUSDT.json").read_text())
    assert again["2025-03-05"]["status"] == "ok"


def test_bad_checksum_is_reported_not_silently_used(tmp_path):
    good = _fake_fetcher()

    def corrupt(url, dest):
        good(url, dest)
        if url.endswith(".CHECKSUM"):
            open(dest, "w").write("0" * 64 + "  f.zip\n")

    res = bh.run(["TESTUSDT"], date(2025, 3, 1), date(2025, 3, 1), out_dir=tmp_path, fetch=corrupt,
                 log=lambda *_: None)
    assert res["problems"] and "checksum" in res["problems"][0][2]
    assert not (tmp_path / "dollar_bars.parquet").exists()


def test_changed_settings_recompute_instead_of_reusing_stale_days(tmp_path):
    """Regression: a short 'trial' run must not poison a later full run with other settings."""
    quiet = dict(out_dir=tmp_path, bars_per_day=20, lookback=2, log=lambda *_: None)
    bh.run(["TESTUSDT"], date(2025, 3, 3), date(2025, 3, 5), warmup=1,
           fetch=_fake_fetcher(), **quiet)
    calls = []
    bh.run(["TESTUSDT"], date(2025, 3, 1), date(2025, 3, 7), warmup=2,
           fetch=_fake_fetcher(calls=calls), **quiet)
    redone = {c.split("-trades-")[1][:10] for c in calls if not c.endswith(".CHECKSUM")}
    assert {"2025-03-03", "2025-03-04"} <= redone  # their trailing windows changed
    assert "2025-03-05" not in redone  # same window as before (3/3, 3/4): correctly reused

    m = json.loads((tmp_path / "manifest_TESTUSDT.json").read_text())
    days = sorted(m)
    for i, k in enumerate(days):
        prior = [m[j]["dollar_volume"] for j in days[:i]][-2:]
        want = np.mean(prior) / 20 if len(prior) >= 2 else None
        assert (m[k]["threshold"] is None) if want is None else (
            m[k]["threshold"] == pytest.approx(want))
    bars = pd.read_parquet(tmp_path / "dollar_bars.parquet")
    assert set(bars["bar_start"].dt.date.astype(str)) == set(days[2:])  # bars from day 3 onward