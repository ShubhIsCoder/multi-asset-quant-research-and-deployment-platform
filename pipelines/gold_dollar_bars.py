"""Gold: dollar bars built from Silver trades.

A bar closes each time cumulative traded dollar value (price*qty) crosses a multiple of the
threshold, so every bar carries roughly equal information instead of equal clock time.
`known_time` = when the last trade of the bar reached our system (bitemporal rule): a model may
only use a bar once now >= known_time. The still-forming last bar is dropped.
"""
import argparse

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from pipelines.common import get_spark

SILVER = "s3a://lake/silver/crypto_trades"
GOLD = "s3a://lake/gold/dollar_bars"
BAR_VERSION = "v1"


def build_bars(trades: DataFrame, thresholds: dict[str, float]) -> DataFrame:
    spark = trades.sparkSession
    thr = spark.createDataFrame(list(thresholds.items()), "symbol string, threshold double")
    w = (Window.partitionBy("symbol").orderBy("trade_time", "trade_id")
         .rowsBetween(Window.unboundedPreceding, Window.currentRow))
    t = (
        trades.join(F.broadcast(thr), "symbol")
        .withColumn("dollars", F.col("price") * F.col("qty"))
        .withColumn("cum_after", F.sum("dollars").over(w))
        .withColumn("cum_before", F.col("cum_after") - F.col("dollars"))
        .withColumn("bar_id", F.floor(F.col("cum_before") / F.col("threshold")).cast("long"))
    )
    order_key = F.struct("trade_time", "trade_id")
    bars = (
        t.groupBy("symbol", "bar_id")
        .agg(
            F.first("threshold").alias("threshold"),
            F.min_by("price", order_key).alias("open"),
            F.max("price").alias("high"),
            F.min("price").alias("low"),
            F.max_by("price", order_key).alias("close"),
            F.sum("qty").alias("volume"),
            F.sum("dollars").alias("dollar_volume"),
            F.sum(F.when(~F.col("is_buyer_maker"), F.col("qty")).otherwise(0.0))
            .alias("taker_buy_volume"),
            F.count("*").alias("n_trades"),
            F.min("trade_time").alias("bar_start"),
            F.max("trade_time").alias("bar_end"),
            F.max("bronze_ingest_time").alias("known_time"),
            F.max("cum_after").alias("close_cum"),
        )
        # keep only bars that actually closed
        .filter(F.col("close_cum") >= (F.col("bar_id") + 1) * F.col("threshold"))
        .withColumn("vwap", F.col("dollar_volume") / F.col("volume"))
        .withColumn("bar_version", F.lit(BAR_VERSION))
        .withColumn("known_time_source", F.lit("observed"))
        .drop("close_cum")
    )
    return bars


def check_bars(bars: DataFrame) -> int:
    """Hard checks. Returns number of failed checks."""
    w = Window.partitionBy("symbol").orderBy("bar_id")
    bad_ohlc = bars.filter(
        (F.col("high") < F.greatest("open", "close"))
        | (F.col("low") > F.least("open", "close"))
        | (F.col("high") < F.col("low"))
    ).count()
    overlap = (
        bars.withColumn("prev_end", F.lag("bar_end").over(w))
        .filter(F.col("bar_start") < F.col("prev_end")).count()
    )
    empty = bars.filter(F.col("n_trades") <= 0).count()
    results = {"ohlc_consistent": bad_ohlc, "bars_do_not_overlap": overlap, "no_empty_bars": empty}
    failures = 0
    for name, n in results.items():
        print(f"[{'FAIL' if n else 'ok  '}] hard {name}: {n}")
        failures += bool(n)
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", nargs="*", default=[],
                    help="per-symbol dollar threshold, e.g. BTCUSDT=2000000 ETHUSDT=800000")
    ap.add_argument("--target-bars", type=int, default=150,
                    help="DEV ONLY: threshold = total dollar volume / target for unset symbols")
    args = ap.parse_args()

    spark = get_spark("gold_dollar_bars")
    trades = spark.read.format("delta").load(SILVER)
    thresholds = {k: float(v) for k, v in (s.split("=") for s in args.threshold)}

    totals = (trades.withColumn("d", F.col("price") * F.col("qty"))
              .groupBy("symbol").agg(F.sum("d").alias("dollars")).collect())
    for r in totals:
        if r["symbol"] not in thresholds:
            thresholds[r["symbol"]] = r["dollars"] / args.target_bars
            print(f"WARN {r['symbol']}: dev threshold {thresholds[r['symbol']]:,.0f} derived from "
                  "ALL data (look-ahead). Use a fixed or trailing threshold for research.")

    bars = build_bars(trades, thresholds).persist()
    failures = check_bars(bars)
    if failures:
        raise SystemExit(f"{failures} hard check(s) failed; not writing Gold")

    (bars.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(GOLD))
    (bars.groupBy("symbol").agg(
        F.count("*").alias("bars"),
        F.round(F.avg(F.col("bar_end").cast("double") - F.col("bar_start").cast("double")), 1)
        .alias("avg_bar_seconds"),
        F.round(F.avg("n_trades"), 1).alias("avg_trades"),
    ).show())


if __name__ == "__main__":
    main()