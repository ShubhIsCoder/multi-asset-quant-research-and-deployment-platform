"""Export Gold dollar bars to a small Parquet file so notebooks can run without Spark."""
from pipelines.common import get_spark

OUT = "data/sample/dollar_bars.parquet"


def main() -> None:
    spark = get_spark("export_bars")
    df = spark.read.format("delta").load("s3a://lake/gold/dollar_bars").orderBy("symbol", "bar_id")
    pdf = df.toPandas()
    pdf.to_parquet(OUT, index=False)
    print(f"wrote {len(pdf)} bars to {OUT}")


if __name__ == "__main__":
    main()