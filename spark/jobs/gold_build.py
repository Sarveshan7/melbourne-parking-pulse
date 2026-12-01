"""Gold layer: occupancy per street block per 15 minutes, the table the model learns from.

Each silver row says "bay X was occupied (or vacant) from A to B". For every 15-minute slot an
interval overlaps, we measure how many seconds the bay was *observed* and how many it was
*occupied*, then sum per block:

    bays_reporting = observed seconds / 900   (average bays with a working sensor in the slot)
    occupied_bays  = occupied seconds / 900   (average bays taken)
    free_bays      = bays_reporting - occupied_bays          <- what we forecast
    occupancy_rate = occupied_bays / bays_reporting

Time-weighting means a car parked for 5 minutes counts as 1/3 of a bay for that slot, and a
bay whose sensor was offline simply isn't counted as reporting.

Inputs   silver/sensor_intervals_2019, silver/block_map_2019, silver/block_segments, silver/dim_segment
Outputs  gold/block_occupancy_15min (partitioned by Melbourne month), gold/dim_block,
         _reports/gold_summary.json, _reports/gold_hourly_profile.csv

Run (inside Docker, from the repo root):
    docker compose run --rm --service-ports gold-build
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

LAKE = os.getenv("LAKE_PATH", "/data/lake")
SILVER = f"{LAKE}/silver"
GOLD = f"{LAKE}/gold"
REPORTS = Path(f"{LAKE}/_reports")
LOCAL_TZ = "Australia/Melbourne"
SLOT_S = 15 * 60
# Melbourne's UTC offset is always a whole number of hours, so 15-minute slots aligned on the
# UTC epoch are also aligned to :00/:15/:30/:45 in local time.


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("parking-pulse-gold")
        # Local hours, weekdays and months below are computed in this time zone.
        .config("spark.sql.session.timeZone", LOCAL_TZ)
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "128"))
        .getOrCreate()
    )


def explode_to_slots(intervals: DataFrame) -> DataFrame:
    """One row per (interval, 15-min slot it overlaps) with the overlapping seconds.

    An interval from 10:05 to 10:20 becomes two rows: slot 10:00 (600 s) and slot 10:15 (300 s).
    """
    start = F.unix_timestamp("arrival_ts")
    end = F.unix_timestamp("departure_ts")
    first_slot = start - F.pmod(start, F.lit(SLOT_S))
    last_slot = (end - 1) - F.pmod(end - 1, F.lit(SLOT_S))  # end is exclusive

    slots = (
        intervals.filter(F.col("block_id").isNotNull() & (F.col("duration_s") > 0))
        .select(
            "bay_id",
            "block_id",
            "vehicle_present",
            start.alias("start_s"),
            end.alias("end_s"),
            F.explode(F.sequence(first_slot, last_slot, F.lit(SLOT_S).cast("long"))).alias("slot_s"),
        )
    )
    slot_end = F.col("slot_s") + SLOT_S
    overlap = F.least(F.col("end_s"), slot_end) - F.greatest(F.col("start_s"), F.col("slot_s"))
    return slots.select(
        "bay_id",
        "block_id",
        "slot_s",
        overlap.alias("observed_s"),
        F.when(F.col("vehicle_present"), overlap).otherwise(F.lit(0)).alias("occupied_s"),
    )


def per_bay_slot(slot_rows: DataFrame) -> DataFrame:
    """Sum per bay and slot. Overlapping intervals (e.g. old and new sensor during a swap) can
    add up to more than 900 s; cap observed time at 900 s and scale occupied time to match."""
    summed = slot_rows.groupBy("block_id", "bay_id", "slot_s").agg(
        F.sum("observed_s").alias("raw_observed_s"), F.sum("occupied_s").alias("raw_occupied_s")
    )
    observed = F.least(F.col("raw_observed_s"), F.lit(SLOT_S))
    return summed.select(
        "block_id",
        "bay_id",
        "slot_s",
        observed.alias("observed_s"),
        (F.col("raw_occupied_s") * observed / F.col("raw_observed_s")).alias("occupied_s"),
        (F.col("raw_observed_s") > SLOT_S + 60).alias("overlapping"),  # >1 min over: real overlap
    )


def per_block_slot(bay_slots: DataFrame) -> DataFrame:
    occupancy = (
        bay_slots.groupBy("block_id", "slot_s")
        .agg(
            (F.sum("observed_s") / SLOT_S).alias("bays_reporting"),
            (F.sum("occupied_s") / SLOT_S).alias("occupied_bays"),
            F.countDistinct("bay_id").alias("bays_seen"),
        )
        .withColumn("free_bays", F.col("bays_reporting") - F.col("occupied_bays"))
        .withColumn("occupancy_rate", F.col("occupied_bays") / F.col("bays_reporting"))
        .withColumn("slot_start", F.timestamp_seconds("slot_s"))
    )
    return occupancy.select(
        "block_id",
        "slot_start",
        F.round("bays_reporting", 3).alias("bays_reporting"),
        F.round("occupied_bays", 3).alias("occupied_bays"),
        F.round("free_bays", 3).alias("free_bays"),
        F.round("occupancy_rate", 4).alias("occupancy_rate"),
        "bays_seen",
        F.date_format("slot_start", "yyyy-MM").alias("slot_month"),  # Melbourne month (session tz)
    )


def build_dim_block(intervals: DataFrame, spark: SparkSession) -> DataFrame:
    """One row per 2019 block: name, match status, bay counts then and now, and a map location."""
    block_map = spark.read.parquet(f"{SILVER}/block_map_2019")
    names = block_map.filter(F.col("block_id").isNotNull()).groupBy("block_id").agg(
        F.first("block_name").alias("block_name"),
        F.max(F.col("match_type").isin("exact", "chain")).alias("served_live"),
        F.first("match_type").alias("match_type"),
    )
    bays_2019 = intervals.filter(F.col("block_id").isNotNull()).groupBy("block_id").agg(
        F.countDistinct("bay_id").alias("bays_2019")
    )
    segments = spark.read.parquet(f"{SILVER}/block_segments").join(
        spark.read.parquet(f"{SILVER}/dim_segment").select("road_segment_id", "lat", "lon", "n_sensor_bays"),
        "road_segment_id",
    )
    today = segments.groupBy("block_id").agg(
        F.avg("lat").alias("lat"),
        F.avg("lon").alias("lon"),
        F.sum("n_sensor_bays").alias("sensor_bays_today"),
    )
    return names.join(bays_2019, "block_id", "left").join(today, "block_id", "left")


def summarise(occupancy: DataFrame, bay_slots: DataFrame) -> tuple[dict, DataFrame]:
    stats = occupancy.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("block_id").alias("blocks"),
        # Epoch seconds don't depend on any time zone; converted to UTC text below.
        F.min(F.unix_timestamp("slot_start")).alias("first_slot_utc"),
        F.max(F.unix_timestamp("slot_start")).alias("last_slot_utc"),
        F.round(F.avg("occupancy_rate"), 4).alias("mean_occupancy_rate"),
        F.percentile_approx("bays_reporting", [0.1, 0.5, 0.9]).alias("bays_reporting_p10_p50_p90"),
        F.round(F.avg((F.col("free_bays") < 1).cast("int")), 4).alias("share_slots_under_1_free_bay"),
    ).first().asDict()
    for key in ("first_slot_utc", "last_slot_utc"):
        if stats[key] is not None:
            stats[key] = datetime.fromtimestamp(stats[key], tz=UTC).isoformat()
    overlaps = bay_slots.agg(F.sum(F.col("overlapping").cast("int"))).first()[0]
    stats["bay_slots_with_overlapping_intervals"] = int(overlaps or 0)

    # Average occupancy by local hour, weekday vs weekend: the city's parking rhythm.
    profile = (
        occupancy.withColumn("hour", F.hour("slot_start"))
        .withColumn("day_type", F.when(F.dayofweek("slot_start").isin(1, 7), "weekend").otherwise("weekday"))
        .groupBy("day_type", "hour")
        .agg(F.round(F.avg("occupancy_rate"), 4).alias("mean_occupancy_rate"))
        .orderBy("day_type", "hour")
    )
    return stats, profile


def main() -> None:
    started = time.time()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    intervals = spark.read.parquet(f"{SILVER}/sensor_intervals_2019")
    print("Spreading intervals across 15-minute slots...")
    bay_slots = per_bay_slot(explode_to_slots(intervals)).persist()  # used twice: aggregation + report
    occupancy = per_block_slot(bay_slots)

    (
        occupancy.repartition("slot_month")
        .write.mode("overwrite")
        .partitionBy("slot_month")
        .parquet(f"{GOLD}/block_occupancy_15min")
    )
    build_dim_block(intervals, spark).coalesce(1).write.mode("overwrite").parquet(f"{GOLD}/dim_block")
    print(f"Wrote gold tables in {time.time() - started:,.0f}s, summarising...")

    stats, profile = summarise(spark.read.parquet(f"{GOLD}/block_occupancy_15min"), bay_slots)
    stats["runtime_s"] = round(time.time() - started)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "gold_summary.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    profile_pd = profile.toPandas()
    profile_pd.to_csv(REPORTS / "gold_hourly_profile.csv", index=False)

    print("\n=== GOLD SUMMARY ===")
    print(json.dumps(stats, indent=2, default=str))
    print("\nMean occupancy by Melbourne hour (weekday | weekend):")
    wide = profile_pd.pivot(index="hour", columns="day_type", values="mean_occupancy_rate")
    print(wide.to_string())
    bay_slots.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
