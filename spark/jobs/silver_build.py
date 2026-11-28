"""Silver layer: give every sensor interval a road-segment (city block) ID.

Inputs
    bronze/sensor_history_2019          from backfill_2019.py
    data/raw/on-street-parking-bays.csv City of Melbourne bays dataset (today's road segments)
    bronze/sensor_events                live feed (optional, used only for the coverage report)

Outputs (under $LAKE_PATH/silver)
    dim_segment              one row per road segment: description, location, bay counts
    dim_kerbside             live KerbsideID -> road segment (joins the live feed to blocks)
    block_map_2019           2019 (street, cross street, cross street) -> road segment + match type
    sensor_intervals_2019    usable 2019 intervals with road_segment_id, partitioned by arrival_date
    _reports/silver_summary.json, _reports/silver_unmatched_blocks.csv

Run (inside Docker, from the repo root):
    docker compose run --rm --service-ports silver-build
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from parking_pulse.blocks import Segment, build_segments, match_blocks

LAKE = os.getenv("LAKE_PATH", "/data/lake")
BAYS_CSV = os.getenv("BAYS_CSV", "/data/raw/on-street-parking-bays.csv")
HISTORY = f"{LAKE}/bronze/sensor_history_2019"
LIVE = f"{LAKE}/bronze/sensor_events"
SILVER = f"{LAKE}/silver"
REPORTS = Path(f"{LAKE}/_reports")

BLOCK_COLUMNS = ["street_name", "between_street1", "between_street2"]
DIM_SEGMENT_COLUMNS = ["road_segment_id", "description", "lat", "lon", "n_bays", "n_sensor_bays", "block_key"]
BLOCK_MAP_COLUMNS = [*BLOCK_COLUMNS, "rows", "road_segment_id", "match_type"]


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("parking-pulse-silver")
        .config("spark.sql.session.timeZone", "Australia/Melbourne")
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "64"))
        .getOrCreate()
    )


# ---------------------------------------------------------------- dimensions (small, pandas)


def load_bays(path: str) -> pd.DataFrame:
    bays = pd.read_csv(path, dtype=str, keep_default_na=False)
    bays.columns = [c.strip() for c in bays.columns]
    required = {"RoadSegmentID", "KerbsideID", "RoadSegmentDescription", "Latitude", "Longitude"}
    missing = required - set(bays.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}; found {list(bays.columns)}")
    bays = bays[bays["RoadSegmentID"].str.strip().str.fullmatch(r"\d+")].copy()
    bays["RoadSegmentID"] = bays["RoadSegmentID"].astype(int)
    bays["KerbsideID"] = bays["KerbsideID"].str.strip()
    for col in ("Latitude", "Longitude"):
        bays[col] = pd.to_numeric(bays[col], errors="coerce")
    return bays


def build_dims(bays: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[Segment], dict]:
    """Road-segment and kerbside dimension tables, plus parsed segments for matching."""
    descriptions = bays.groupby("RoadSegmentID")["RoadSegmentDescription"].first()
    segments = build_segments(descriptions.items())
    key_by_id = {s.road_segment_id: s.key for s in segments}

    has_sensor = bays["KerbsideID"] != ""
    dim_segment = (
        bays.groupby("RoadSegmentID")
        .agg(
            description=("RoadSegmentDescription", "first"),
            lat=("Latitude", "mean"),
            lon=("Longitude", "mean"),
            n_bays=("RoadSegmentID", "size"),
        )
        .join(bays[has_sensor].groupby("RoadSegmentID")["KerbsideID"].nunique().rename("n_sensor_bays"))
        .fillna({"n_sensor_bays": 0})
        .reset_index()
        .rename(columns={"RoadSegmentID": "road_segment_id"})
    )
    dim_segment["n_sensor_bays"] = dim_segment["n_sensor_bays"].astype(int)
    dim_segment["block_key"] = dim_segment["road_segment_id"].map(key_by_id)

    kerbside = bays.loc[has_sensor, ["KerbsideID", "RoadSegmentID"]].drop_duplicates()
    conflicts = int(kerbside["KerbsideID"].duplicated().sum())  # one kerbside listed under 2+ segments
    dim_kerbside = (
        kerbside.drop_duplicates("KerbsideID")
        .rename(columns={"KerbsideID": "kerbside_id", "RoadSegmentID": "road_segment_id"})
        .reset_index(drop=True)
    )

    stats = {
        "segments_total": int(dim_segment.shape[0]),
        "segments_parseable": len(segments),
        "kerbsides_with_segment": int(dim_kerbside.shape[0]),
        "kerbside_segment_conflicts": conflicts,
    }
    return dim_segment, dim_kerbside, segments, stats


def build_block_map(history_blocks: pd.DataFrame, segments: list[Segment]) -> pd.DataFrame:
    """history_blocks: distinct 2019 (street_name, between_street1, between_street2, rows)."""
    triples = list(history_blocks[BLOCK_COLUMNS].itertuples(index=False, name=None))
    matches = match_blocks(triples, segments)
    block_map = history_blocks.copy()
    block_map["road_segment_id"] = pd.array([m.road_segment_id for m in matches], dtype="Int64")
    block_map["match_type"] = [m.match_type for m in matches]
    return block_map


# ---------------------------------------------------------------- big table (Spark)


def attach_segments(history: DataFrame, block_map: DataFrame) -> DataFrame:
    """Usable 2019 intervals + road_segment_id. block_map is tiny, so it's broadcast."""
    cond = [history[c].eqNullSafe(block_map[c]) for c in BLOCK_COLUMNS]
    joined = history.filter(F.col("is_usable")).join(
        F.broadcast(block_map.select(*BLOCK_COLUMNS, "road_segment_id", "match_type")), cond, "left"
    )
    return joined.select(
        F.col("street_marker").alias("bay_id"),  # sensors were swapped mid-year; the marker is the bay
        "device_id",
        "road_segment_id",
        F.coalesce(F.col("match_type"), F.lit("no_candidate")).alias("match_type"),
        "arrival_ts",
        "departure_ts",
        "duration_s",
        "vehicle_present",
        "in_violation",
        "sign",
        "side_of_street_code",
        "area_name",
        *[history[c] for c in BLOCK_COLUMNS],
        "flag_zero_length",
        "flag_duration_mismatch",
        "flag_dst_ambiguous",
        "arrival_date",
    )


DIM_SEGMENT_SCHEMA = (
    "road_segment_id int, description string, lat double, lon double, "
    "n_bays int, n_sensor_bays int, block_key string"
)
DIM_KERBSIDE_SCHEMA = "kerbside_id string, road_segment_id int"
BLOCK_MAP_SCHEMA = (
    "street_name string, between_street1 string, between_street2 string, "
    "rows long, road_segment_id int, match_type string"
)


def to_spark(spark: SparkSession, df: pd.DataFrame, schema: str) -> DataFrame:
    """pandas -> Spark via plain Python values and an explicit schema.

    Avoids pandas/Arrow version quirks and type inference failing on all-null columns.
    """
    def plain(v):
        if v is None or v is pd.NA or (isinstance(v, float) and pd.isna(v)):
            return None
        return v.item() if hasattr(v, "item") else v  # numpy scalar -> Python

    rows = [tuple(plain(v) for v in r) for r in df.itertuples(index=False, name=None)]
    return spark.createDataFrame(rows, schema)


def main() -> None:
    started = time.time()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Loading bays from {BAYS_CSV}")
    dim_segment, dim_kerbside, segments, stats = build_dims(load_bays(BAYS_CSV))

    history = spark.read.parquet(HISTORY)
    print("Finding distinct 2019 street blocks...")
    history_blocks = (
        history.filter(F.col("is_usable")).groupBy(*BLOCK_COLUMNS).count().withColumnRenamed("count", "rows")
    ).toPandas()
    block_map = build_block_map(history_blocks, segments)

    # Small tables: one file each.
    block_map_sdf = to_spark(spark, block_map[BLOCK_MAP_COLUMNS], BLOCK_MAP_SCHEMA)
    small_tables = {
        "dim_segment": to_spark(spark, dim_segment[DIM_SEGMENT_COLUMNS], DIM_SEGMENT_SCHEMA),
        "dim_kerbside": to_spark(spark, dim_kerbside, DIM_KERBSIDE_SCHEMA),
        "block_map_2019": block_map_sdf,
    }
    for name, table in small_tables.items():
        table.coalesce(1).write.mode("overwrite").parquet(f"{SILVER}/{name}")

    print("Writing silver intervals...")
    (
        attach_segments(history, block_map_sdf)
        .repartition("arrival_date")
        .write.mode("overwrite")
        .partitionBy("arrival_date")
        .parquet(f"{SILVER}/sensor_intervals_2019")
    )

    # ---- report
    total_rows = int(block_map["rows"].sum())
    by_type = block_map.groupby("match_type").agg(blocks=("rows", "size"), rows=("rows", "sum"))
    matched = block_map["road_segment_id"].notna()
    summary = {
        **stats,
        "blocks_2019": int(len(block_map)),
        "blocks_matched": int(matched.sum()),
        "block_match_rate": round(float(matched.mean()), 4),
        "row_match_rate": round(float(block_map.loc[matched, "rows"].sum() / total_rows), 4),
        "matched_segments": int(block_map.loc[matched, "road_segment_id"].nunique()),
        "by_match_type": {k: {"blocks": int(v.blocks), "rows": int(v.rows)} for k, v in by_type.iterrows()},
    }

    if Path(LIVE).exists():
        live_ids = spark.read.parquet(LIVE).select("kerbside_id").distinct().toPandas()["kerbside_id"]
        mapped = dim_kerbside[dim_kerbside["kerbside_id"].isin(set(live_ids))]
        trained_segments = set(block_map.loc[matched, "road_segment_id"].astype(int))
        summary["live_kerbsides"] = int(live_ids.nunique())
        summary["live_kerbsides_with_segment"] = int(mapped.shape[0])
        summary["live_kerbsides_in_2019_matched_segments"] = int(
            mapped["road_segment_id"].isin(trained_segments).sum()
        )

    summary["runtime_s"] = round(time.time() - started)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "silver_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    unmatched = block_map[~matched].sort_values("rows", ascending=False)
    unmatched.to_csv(REPORTS / "silver_unmatched_blocks.csv", index=False)

    print("\n=== SILVER SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nTop unmatched blocks (full list in {REPORTS / 'silver_unmatched_blocks.csv'}):")
    print(unmatched.head(15).to_string(index=False) if len(unmatched) else "  none")
    spark.stop()


if __name__ == "__main__":
    main()
