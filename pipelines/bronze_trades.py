"""Bronze: raw, append-only. Keep the payload untouched + Kafka metadata + ingest_time."""
import os

from pyspark.sql import functions as F

from pipelines.common import get_spark

TOPIC = "raw.crypto.trades"
PATH = "s3a://lake/bronze/crypto_trades"
CKPT = "s3a://lake/_checkpoints/bronze_crypto_trades"


def main() -> None:
    spark = get_spark("bronze_crypto_trades")
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", os.environ["KAFKA_BOOTSTRAP"])
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", 10000)
        .load()
    )
    bronze = raw.select(
        F.col("key").cast("string").alias("kafka_key"),
        F.col("value").cast("string").alias("raw_json"),
        F.col("topic"), F.col("partition"), F.col("offset"),
        F.col("timestamp").alias("kafka_ts"),
        F.current_timestamp().alias("ingest_time"),
    ).withColumn("ingest_date", F.to_date("ingest_time"))
    (
        bronze.writeStream.format("delta")
        .option("checkpointLocation", CKPT)
        .partitionBy("ingest_date")
        .outputMode("append")
        .start(PATH)
        .awaitTermination()
    )
    (        bronze.writeStream.format("delta")
        .trigger(processingTime="10 seconds")
        .option("checkpointLocation", CKPT)
    )


if __name__ == "__main__":
    main()
