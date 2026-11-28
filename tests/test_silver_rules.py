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