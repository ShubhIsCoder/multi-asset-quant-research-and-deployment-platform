"""Silver: typed, validated, deduplicated trades. Batch and idempotent (Delta MERGE).

Reads only Bronze rows newer than what Silver has seen (use --full to reprocess everything).
Bad rows go to a quarantine table with a reason instead of being silently dropped.
Both event time (when it happened) and ingest time (when we learned it) are kept.
"""
import argparse
from datetime import datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from pipelines import quality
from pipelines.common import get_spark

BRONZE = "s3a://lake/bronze/crypto_trades"
SILVER = "s3a://lake/silver/crypto_trades"
QUARANTINE = "s3a://lake/quarantine/crypto_trades"
QUALITY_RUNS = "s3a://lake/quality/crypto_trades_runs"

WIRE_SCHEMA = T.StructType([
    T.StructField("source", T.StringType()),
    T.StructField("symbol", T.StringType()),
    T.StructField("trade_id", T.LongType()),
    T.StructField("price", T.DoubleType()),
    T.StructField("qty", T.DoubleType()),
    T.StructField("event_time_ms", T.LongType()),
    T.StructField("trade_time_ms", T.LongType()),
    T.StructField("is_buyer_maker", T.BooleanType()),
])


def parse(bronze: DataFrame) -> DataFrame:
    return (
        bronze.withColumn("p", F.from_json("raw_json", WIRE_SCHEMA))
        .select(
            F.col("p.*"),
            "raw_json",
            F.col("ingest_time").alias("bronze_ingest_time"),
            F.col("offset").alias("kafka_offset"),
        )
        .withColumn("reject_reason", quality.reject_reason())
    )


def dedupe(df: DataFrame) -> DataFrame:
    """Keep the first-seen copy of each (symbol, trade_id): earliest ingest, then offset."""
    w = Window.partitionBy("symbol", "trade_id").orderBy(
        F.col("bronze_ingest_time").asc(), F.col("kafka_offset").asc())
    return df.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")


def to_silver(valid: DataFrame) -> DataFrame:
    return (
        valid.withColumn("event_time", (F.col("event_time_ms") / 1000).cast("timestamp"))
        .withColumn("trade_time", (F.col("trade_time_ms") / 1000).cast("timestamp"))
        .withColumn("trade_date", F.to_date("trade_time"))
        .withColumn("silver_time", F.current_timestamp())
        .select(
            "symbol", "trade_id", "price", "qty", "is_buyer_maker", "source",
            "event_time", "trade_time", "trade_date",
            "bronze_ingest_time", "kafka_offset", "silver_time",
        )
    )


def incremental_bronze(spark, full: bool) -> DataFrame:
    bronze = spark.read.format("delta").load(BRONZE)
    if not full and DeltaTable.isDeltaTable(spark, SILVER):
        last = (spark.read.format("delta").load(SILVER)
                .agg(F.max("bronze_ingest_time")).first()[0])
        if last is not None:
            # >= (not >) is deliberate: re-reading the boundary is safe because MERGE is idempotent
            bronze = bronze.filter(F.col("ingest_time") >= F.lit(last))
    return bronze


def upsert(spark, df: DataFrame) -> None:
    if not DeltaTable.isDeltaTable(spark, SILVER):
        df.write.format("delta").partitionBy("trade_date").save(SILVER)
        return
    (
        DeltaTable.forPath(spark, SILVER).alias("t")
        .merge(df.alias("s"),
               "t.symbol = s.symbol AND t.trade_id = s.trade_id AND t.trade_date = s.trade_date")
        .whenNotMatchedInsertAll()
        .execute()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="reprocess all of Bronze")
    args = ap.parse_args()

    spark = get_spark("silver_crypto_trades")
    parsed = parse(incremental_bronze(spark, args.full)).persist()
    n_read = parsed.count()
    if n_read == 0:
        print("No new Bronze rows. Nothing to do.")
        return

    bad = parsed.filter(F.col("reject_reason").isNotNull())
    n_bad = bad.count()
    if n_bad:
        (bad.select("raw_json", "reject_reason", "bronze_ingest_time", "kafka_offset")
         .withColumn("quarantined_at", F.current_timestamp())
         .write.format("delta").mode("append").save(QUARANTINE))

    good = to_silver(dedupe(parsed.filter(F.col("reject_reason").isNull())))
    upsert(spark, good)
    parsed.unpersist()

    silver = spark.read.format("delta").load(SILVER)
    checks = quality.run_checks(silver)
    hard_failures = quality.report(checks)
    missing = next(c.failed_rows for c in checks if c.name == "trade_id_continuity")

    summary = spark.createDataFrame(
        [(datetime.now(timezone.utc), n_read, n_bad, silver.count(), missing, hard_failures)],
        "run_time timestamp, bronze_rows_read long, quarantined long, silver_rows long, "
        "missing_trades long, hard_failures int",
    )
    summary.write.format("delta").mode("append").save(QUALITY_RUNS)

    print(f"read={n_read} quarantined={n_bad} silver_total={silver.count()}")
    if hard_failures:
        raise SystemExit(f"{hard_failures} hard data-quality check(s) failed")


if __name__ == "__main__":
    main()