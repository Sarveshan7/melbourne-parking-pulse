"""Backfill: City of Melbourne 2019 parking sensor history (42.7M rows) -> bronze Parquet.

Each input row is a *status interval*: bay X was occupied (VehiclePresent=True) or
vacant (False) from ArrivalTime to DepartureTime. Times are Melbourne local time
with no offset, so they are converted to UTC here, the same as the live feed.

Bad rows are flagged, never dropped: later layers decide what to exclude, and the
flag counts become the data-quality section of the README.

Run (inside Docker, from the repo root):
    docker compose run --rm backfill-2019
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

INPUT_CSV = os.getenv("HISTORY_CSV", "/data/raw/On-street_Car_Parking_Sensor_Data_-_2019.csv")
LAKE = os.getenv("LAKE_PATH", "/data/lake")
OUTPUT = f"{LAKE}/bronze/sensor_history_2019"
REPORT = f"{LAKE}/_reports/backfill_2019_summary.json"

LOCAL_TZ = "Australia/Melbourne"
TIME_FORMAT = "MM/dd/yyyy hh:mm:ss a"  # e.g. 11/03/2019 03:00:56 AM
MAX_INTERVAL_S = 24 * 3600  # an interval longer than a day is almost certainly a sensor fault
DURATION_TOLERANCE_MIN = 1.0  # the file's DurationMinutes is rounded to whole minutes

# Explicit schema: no inference pass over 7.45 GB, and types we control.
# Fields that might hold junk (times, duration, booleans, sign plate) are read as
# strings and converted with try_* functions, so one bad value can't fail the job.
RAW_SCHEMA = StructType(
    [
        StructField("DeviceId", IntegerType()),
        StructField("ArrivalTime", StringType()),
        StructField("DepartureTime", StringType()),
        StructField("DurationMinutes", StringType()),
        StructField("StreetMarker", StringType()),
        StructField("SignPlateID", StringType()),
        StructField("Sign", StringType()),
        StructField("AreaName", StringType()),
        StructField("StreetId", IntegerType()),
        StructField("StreetName", StringType()),
        StructField("BetweenStreet1ID", IntegerType()),
        StructField("BetweenStreet1", StringType()),
        StructField("BetweenStreet2ID", IntegerType()),
        StructField("BetweenStreet2", StringType()),
        StructField("SideOfStreet", IntegerType()),
        StructField("SideOfStreetCode", StringType()),
        StructField("SideName", StringType()),
        StructField("BayId", IntegerType()),
        StructField("InViolation", StringType()),
        StructField("VehiclePresent", StringType()),
        StructField("_corrupt_record", StringType()),  # filled when a line doesn't fit the schema
    ]
)

FLAG_COLUMNS = [
    "flag_corrupt_row",
    "flag_unparseable_time",
    "flag_end_before_start",
    "flag_zero_length",
    "flag_over_24h",
    "flag_duration_mismatch",
    "flag_dst_ambiguous",
]
# Rows with these flags can't be used for occupancy at all.
BLOCKING_FLAGS = ["flag_corrupt_row", "flag_unparseable_time", "flag_end_before_start", "flag_over_24h"]


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("parking-pulse-backfill-2019")
        .config("spark.sql.session.timeZone", LOCAL_TZ)  # display only; stored values are UTC instants
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "64"))
        .getOrCreate()
    )


def read_raw(spark: SparkSession, path: str) -> DataFrame:
    return (
        spark.read.option("header", True)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .schema(RAW_SCHEMA)
        .csv(path)
    )


def parse_wall_clock(raw: Column) -> Column:
    """'MM/dd/yyyy hh:mm:ss a' -> local wall-clock time (TIMESTAMP_NTZ), or null for junk.

    Plain to_timestamp_ntz raises on bad input under ANSI mode (the default in Spark 4),
    so try_to_timestamp screens the value first. Working in TIMESTAMP_NTZ keeps the
    result independent of the Spark session time zone.
    """
    return F.when(
        F.try_to_timestamp(raw, F.lit(TIME_FORMAT)).isNotNull(),
        F.to_timestamp_ntz(raw, F.lit(TIME_FORMAT)),
    )


def local_to_utc(wall_clock: Column) -> Column:
    """Pin a Melbourne wall-clock time to a UTC instant (TIMESTAMP).

    During the April DST change, 2:00-3:00 am happens twice; Java picks the earlier
    (daylight-saving) offset. In October that hour doesn't exist and is shifted forward.
    Both cases are flagged by in_dst_transition_hour.
    """
    return F.make_timestamp(
        F.year(wall_clock), F.month(wall_clock), F.dayofmonth(wall_clock),
        F.hour(wall_clock), F.minute(wall_clock), F.second(wall_clock),
        F.lit(LOCAL_TZ),
    )


def in_dst_transition_hour(wall_clock: Column) -> Column:
    """True for local times between 2:00 and 3:00 am on Victoria's DST change days
    (first Sunday of April and October since 2008): ambiguous or non-existent times."""
    return (
        F.month(wall_clock).isin(4, 10)
        & (F.dayofweek(wall_clock) == 1)  # Sunday
        & (F.dayofmonth(wall_clock) <= 7)
        & (F.hour(wall_clock) == 2)
    )


def to_bool(raw: Column) -> Column:
    v = F.lower(F.trim(raw))
    return F.when(v == "true", True).when(v == "false", False)


def clean(raw: DataFrame) -> DataFrame:
    """Typed, UTC, snake_case history with quality flags. Pure transformation, unit tested."""
    df = raw.withColumn("_arr_local", parse_wall_clock(F.col("ArrivalTime"))).withColumn(
        "_dep_local", parse_wall_clock(F.col("DepartureTime"))
    )
    df = df.select(
        F.col("DeviceId").alias("device_id"),
        F.col("BayId").alias("bay_id"),
        F.trim("StreetMarker").alias("street_marker"),
        local_to_utc(F.col("_arr_local")).alias("arrival_ts"),
        local_to_utc(F.col("_dep_local")).alias("departure_ts"),
        F.expr("try_cast(regexp_replace(trim(DurationMinutes), ',', '') AS DOUBLE)").alias(
            "duration_min_reported"
        ),
        to_bool(F.col("VehiclePresent")).alias("vehicle_present"),
        to_bool(F.col("InViolation")).alias("in_violation"),
        F.expr("try_cast(try_cast(SignPlateID AS DOUBLE) AS INT)").alias("sign_plate_id"),
        F.trim("Sign").alias("sign"),
        F.trim("AreaName").alias("area_name"),
        F.col("StreetId").alias("street_id"),
        F.trim("StreetName").alias("street_name"),
        F.col("BetweenStreet1ID").alias("between_street1_id"),
        F.trim("BetweenStreet1").alias("between_street1"),
        F.col("BetweenStreet2ID").alias("between_street2_id"),
        F.trim("BetweenStreet2").alias("between_street2"),
        F.trim("SideOfStreetCode").alias("side_of_street_code"),
        F.trim("SideName").alias("side_name"),
        (in_dst_transition_hour(F.col("_arr_local")) | in_dst_transition_hour(F.col("_dep_local"))).alias(
            "_dst"
        ),
        # Melbourne calendar date of the arrival: matches how people think about parking
        # days and how the live bronze layer is partitioned.
        F.to_date(F.col("_arr_local")).alias("arrival_date"),
        F.col("_corrupt_record").alias("corrupt_record"),
    )

    duration_s = F.col("departure_ts").cast("long") - F.col("arrival_ts").cast("long")
    df = df.withColumn("duration_s", duration_s)

    computed_min = F.col("duration_s") / 60.0
    df = (
        df.withColumn("flag_corrupt_row", F.col("corrupt_record").isNotNull())
        .withColumn(
            "flag_unparseable_time", F.col("arrival_ts").isNull() | F.col("departure_ts").isNull()
        )
        .withColumn("flag_end_before_start", F.coalesce(F.col("duration_s") < 0, F.lit(False)))
        .withColumn("flag_zero_length", F.coalesce(F.col("duration_s") == 0, F.lit(False)))
        .withColumn("flag_over_24h", F.coalesce(F.col("duration_s") > MAX_INTERVAL_S, F.lit(False)))
        .withColumn(
            "flag_duration_mismatch",
            F.coalesce(
                F.abs(F.col("duration_min_reported") - computed_min) > DURATION_TOLERANCE_MIN,
                F.lit(False),
            ),
        )
        .withColumn("flag_dst_ambiguous", F.coalesce(F.col("_dst"), F.lit(False)))
        .drop("_dst")
    )

    blocking = F.lit(False)
    for flag in BLOCKING_FLAGS:
        blocking = blocking | F.col(flag)
    return df.withColumn("is_usable", ~blocking)


def summarise(df: DataFrame) -> dict:
    """One pass over the written Parquet for the data-quality report."""
    aggs = [
        F.count(F.lit(1)).alias("rows"),
        F.sum(F.col("is_usable").cast("int")).alias("usable_rows"),
        F.countDistinct("device_id").alias("distinct_devices"),
        F.countDistinct("street_marker").alias("distinct_street_markers"),
        F.countDistinct("street_name", "between_street1", "between_street2").alias("distinct_street_blocks"),
        # Epoch seconds don't depend on any time zone; converted to UTC text below.
        F.min(F.unix_timestamp("arrival_ts")).alias("first_arrival_utc"),
        F.max(F.unix_timestamp("departure_ts")).alias("last_departure_utc"),
        F.avg(F.col("vehicle_present").cast("int")).alias("share_occupied_intervals"),
        F.percentile_approx("duration_s", [0.5, 0.95, 0.99]).alias("duration_s_p50_p95_p99"),
    ] + [F.sum(F.col(f).cast("int")).alias(f) for f in FLAG_COLUMNS]

    row = df.agg(*aggs).first().asDict()
    for key in ("first_arrival_utc", "last_departure_utc"):
        if row[key] is not None:
            row[key] = datetime.fromtimestamp(row[key], tz=UTC).isoformat()
    if row["share_occupied_intervals"] is not None:
        row["share_occupied_intervals"] = round(row["share_occupied_intervals"], 4)
    return row


def main() -> None:
    started = time.time()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Reading {INPUT_CSV}")
    history = clean(read_raw(spark, INPUT_CSV))

    # Shuffle by date so each day is written by one task: ~365 files of reasonable
    # size instead of (input splits x days) ≈ 20,000 tiny files.
    (
        history.repartition("arrival_date")
        .write.mode("overwrite")
        .partitionBy("arrival_date")
        .parquet(OUTPUT)
    )
    print(f"Wrote {OUTPUT} in {time.time() - started:,.0f}s, summarising...")

    summary = summarise(spark.read.parquet(OUTPUT))
    summary["runtime_s"] = round(time.time() - started)
    summary["input"] = INPUT_CSV

    Path(REPORT).parent.mkdir(parents=True, exist_ok=True)
    Path(REPORT).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    width = max(len(k) for k in summary)
    print("\n=== BACKFILL 2019 SUMMARY ===")
    for key, value in summary.items():
        print(f"{key:<{width}}  {value:,}" if isinstance(value, int) else f"{key:<{width}}  {value}")
    print(f"\nReport saved to {REPORT}")
    spark.stop()


if __name__ == "__main__":
    main()
