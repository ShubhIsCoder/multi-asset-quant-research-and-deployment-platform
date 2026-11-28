"""Data-quality rules and checks for Silver crypto trades (plain PySpark, no extra deps)."""
from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


def reject_reason():
    """Column holding a reason string when a parsed row is unusable, else NULL."""
    return (
        F.when(F.col("symbol").isNull() | F.col("trade_id").isNull(),
               F.lit("missing_key_or_unparsable"))
        .when(F.col("price").isNull() | (F.col("price") <= 0), F.lit("bad_price"))
        .when(F.col("qty").isNull() | (F.col("qty") <= 0), F.lit("bad_qty"))
        .when(F.col("event_time_ms").isNull() | F.col("trade_time_ms").isNull(),
              F.lit("missing_time"))
    )


@dataclass
class Check:
    name: str
    severity: str  # "hard" blocks the pipeline; "warn" is reported only
    failed_rows: int
    detail: str = ""

    @property
    def failed(self) -> bool:
        return self.failed_rows > 0


def trade_id_gaps(df: DataFrame) -> DataFrame:
    """Per symbol, find holes in the (sequential) exchange trade_id: missing = lost trades."""
    w = Window.partitionBy("symbol").orderBy("trade_id")
    gaps = df.select(
        "symbol",
        (F.col("trade_id") - F.lag("trade_id").over(w) - 1).alias("missing"),
    ).filter(F.col("missing") > 0)
    return gaps.groupBy("symbol").agg(
        F.count("*").alias("n_gaps"),
        F.sum("missing").alias("missing_trades"),
        F.max("missing").alias("max_gap"),
    )


def run_checks(silver: DataFrame) -> list[Check]:
    dupes = silver.groupBy("symbol", "trade_id").count().filter("count > 1").count()
    nulls = silver.filter(
        F.col("symbol").isNull() | F.col("trade_id").isNull()
        | F.col("price").isNull() | F.col("qty").isNull()
    ).count()
    nonpos = silver.filter((F.col("price") <= 0) | (F.col("qty") <= 0)).count()
    future = silver.filter(
        F.col("trade_time") > F.col("bronze_ingest_time") + F.expr("INTERVAL 60 SECONDS")
    ).count()
    gap_rows = trade_id_gaps(silver).collect()
    missing = sum(int(r["missing_trades"]) for r in gap_rows)
    detail = ", ".join(f"{r['symbol']}: {r['missing_trades']} missing in {r['n_gaps']} gaps"
                       for r in gap_rows)
    return [
        Check("no_duplicate_keys", "hard", dupes),
        Check("no_null_required_columns", "hard", nulls),
        Check("positive_price_and_qty", "hard", nonpos),
        Check("trade_time_not_in_future", "warn", future,
              "clock skew or bad feed; tolerance 60s"),
        Check("trade_id_continuity", "warn", missing, detail),
    ]


def report(checks: list[Check]) -> int:
    """Print results; return the number of failed HARD checks."""
    hard_failures = 0
    for c in checks:
        status = "FAIL" if c.failed else "ok"
        print(f"[{status:4}] {c.severity:4} {c.name}: {c.failed_rows} {c.detail}")
        if c.failed and c.severity == "hard":
            hard_failures += 1
    return hard_failures