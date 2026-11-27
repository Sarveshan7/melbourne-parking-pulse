"""Bronze layer: Kafka sensor events -> de-duplicated Parquet, partitioned by event date.

Uses *event time* (the sensor's status_ts), not Kafka arrival time, so late
relay updates are placed correctly and the watermark means what it says.

Run inside the spark container:
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
        spark/jobs/bronze_stream.py
"""

from __future__ import annotations

import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
SENSOR_TOPIC = os.getenv("SENSOR_TOPIC", "parking.sensor.events")
LAKE = os.getenv("LAKE_PATH", "/data/lake")
TRIGGER = os.getenv("BRONZE_TRIGGER", "30 seconds")
# The City's relay network can delay updates; keep 15 min of de-dup state.
WATERMARK = os.getenv("BRONZE_WATERMARK", "15 minutes")

EVENT_SCHEMA = StructType(
    [
        StructField("kerbside_id", StringType(), False),
        StructField("status", StringType(), False),
        StructField("status_ts", StringType(), False),
        StructField("last_updated", StringType(), True),
        StructField("zone_number", IntegerType(), True),
        StructField("lat", DoubleType(), True),
        StructField("lon", DoubleType(), True),
        StructField("ingested_at", StringType(), True),
    ]
)


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("parking-pulse-bronze")
        .config("spark.sql.session.timeZone", "Australia/Melbourne")
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "4"))
        .getOrCreate()
    )


def parse_events(kafka_df: DataFrame) -> DataFrame:
    """Kafka value bytes -> typed event columns. Separated out so it can be unit tested."""
    return (
        kafka_df.select(
            F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"),
            F.col("timestamp").alias("kafka_ts"),
        )
        .select("e.*", "kafka_ts")
        .withColumn("event_ts", F.to_timestamp("status_ts"))
        .withColumn("ingested_ts", F.to_timestamp("ingested_at"))
        .drop("status_ts", "ingested_at")
        .withColumn("event_date", F.to_date("event_ts"))
        # Drop malformed messages rather than failing the stream.
        .filter(F.col("kerbside_id").isNotNull() & F.col("event_ts").isNotNull())
    )


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", SENSOR_TOPIC)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    events = (
        parse_events(raw)
        .withWatermark("event_ts", WATERMARK)
        # Poller restarts re-send a full snapshot; drop the repeats.
        .dropDuplicatesWithinWatermark(["kerbside_id", "event_ts"])
    )

    query = (
        events.writeStream.queryName("bronze_sensor_events")
        .format("parquet")
        .option("path", f"{LAKE}/bronze/sensor_events")
        .option("checkpointLocation", f"{LAKE}/_checkpoints/bronze_sensor_events")
        .partitionBy("event_date")
        .outputMode("append")
        .trigger(processingTime=TRIGGER)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
