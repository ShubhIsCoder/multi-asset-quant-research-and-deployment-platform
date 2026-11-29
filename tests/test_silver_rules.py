"""Spark-based tests. Skipped automatically where Java/PySpark/Delta aren't installed (CI).
Run inside the container:  docker compose exec spark pytest -q tests/test_silver_rules.py
"""
import shutil
from datetime import datetime

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")
if shutil.which("java") is None:
    pytest.skip("java not installed", allow_module_level=True)

from pyspark.sql import SparkSession  # noqa: E402

from pipelines import quality, silver_trades  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false").getOrCreate()
    yield s
    s.stop()


def _bronze(spark, rows):
    return spark.createDataFrame(
        rows, "raw_json string, ingest_time timestamp, offset long")


def _json(symbol="BTCUSDT", tid=1, price=100.0, qty=1.0):
    sym = f'"{symbol}"' if symbol else "null"
    return (f'{{"source":"binance","symbol":{sym},"trade_id":{tid},"price":{price},'
            f'"qty":{qty},"event_time_ms":1000,"trade_time_ms":1000,"is_buyer_maker":false}}')


def test_reject_reasons(spark):
    t = datetime(2026, 1, 1)
    df = _bronze(spark, [
        (_json(), t, 1),
        (_json(tid=2, price=0.0), t, 2),
        (_json(tid=3, qty=-1.0), t, 3),
        ("not json", t, 4),
        (_json(symbol=None, tid=5), t, 5),
    ])
    out = {r["kafka_offset"]: r["reject_reason"] for r in silver_trades.parse(df).collect()}
    assert out[1] is None
    assert out[2] == "bad_price"
    assert out[3] == "bad_qty"
    assert out[4] == "missing_key_or_unparsable"
    assert out[5] == "missing_key_or_unparsable"


def test_dedupe_keeps_earliest_ingest(spark):
    early, late = datetime(2026, 1, 1, 0, 0), datetime(2026, 1, 1, 0, 5)
    df = _bronze(spark, [(_json(), late, 20), (_json(), early, 10), (_json(tid=2), late, 21)])
    out = silver_trades.dedupe(silver_trades.parse(df)).collect()
    assert len(out) == 2
    assert {r["kafka_offset"] for r in out} == {10, 21}


def test_trade_id_gap_detection(spark):
    rows = [("BTCUSDT", i) for i in (1, 2, 5, 6, 9)]
    df = spark.createDataFrame(rows, "symbol string, trade_id long")
    row = quality.trade_id_gaps(df).collect()[0]
    assert row["missing_trades"] == 4 and row["n_gaps"] == 2 and row["max_gap"] == 2


def test_dollar_bars_close_on_threshold_and_drop_open_bar(spark):
    from pipelines import gold_dollar_bars as gold

    prices = [300.0, 500.0, 400.0, 600.0, 500.0, 100.0]  # qty=1, so dollars == price
    rows = [
        ("BTCUSDT", i + 1, p, 1.0, i % 2 == 0, datetime(2026, 1, 1, 0, 0, i),
         datetime(2026, 1, 1, 0, 1, 0))
        for i, p in enumerate(prices)
    ]
    trades = spark.createDataFrame(
        rows,
        "symbol string, trade_id long, price double, qty double, is_buyer_maker boolean, "
        "trade_time timestamp, bronze_ingest_time timestamp",
    )
    bars = gold.build_bars(trades, {"BTCUSDT": 1000.0}).orderBy("bar_id").collect()
    assert len(bars) == 2  # the 3rd, still-forming bar is dropped
    b0, b1 = bars
    assert (b0["open"], b0["high"], b0["low"], b0["close"], b0["n_trades"]) == (
        300.0, 500.0, 300.0, 400.0, 3)
    assert (b1["open"], b1["close"], b1["n_trades"], b1["dollar_volume"]) == (
        600.0, 500.0, 2, 1100.0)
    assert gold.check_bars(gold.build_bars(trades, {"BTCUSDT": 1000.0})) == 0


def test_pandas_builder_matches_spark_builder(spark):
    """History (pandas, streaming) and live (Spark) bars must be the same bars."""
    import numpy as np
    import pandas as pd

    from pipelines import gold_dollar_bars as gold
    from pipelines.pandas_bars import BarBuilder

    rng = np.random.default_rng(7)
    n = 4000
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    qty = rng.uniform(0.01, 2.0, n)
    maker = rng.random(n) < 0.5
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.cumsum(rng.integers(1, 40, n)), unit="ms")
    thr = float((price * qty).sum() / 50)

    pdf = pd.DataFrame({"price": price, "qty": qty, "time": t, "is_buyer_maker": maker})
    b = BarBuilder("X", thr)
    mine = pd.concat([b.update(pdf.iloc[i:i + 500]) for i in range(0, n, 500)], ignore_index=True)

    rows = [("X", i + 1, float(price[i]), float(qty[i]), bool(maker[i]), t[i].to_pydatetime(),
             t[i].to_pydatetime()) for i in range(n)]
    trades = spark.createDataFrame(
        rows, "symbol string, trade_id long, price double, qty double, is_buyer_maker boolean, "
              "trade_time timestamp, bronze_ingest_time timestamp")
    theirs = gold.build_bars(trades, {"X": thr}).orderBy("bar_start").toPandas()

    assert len(mine) == len(theirs) > 30
    for col in ("bar_id", "n_trades"):
        assert (mine[col].to_numpy() == theirs[col].to_numpy()).all()
    for col in ("open", "high", "low", "close", "volume", "dollar_volume", "taker_buy_volume"):
        assert np.allclose(mine[col], theirs[col]), col
    assert (mine["bar_start"].to_numpy() == theirs["bar_start"].to_numpy()).all()