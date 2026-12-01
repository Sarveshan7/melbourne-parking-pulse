"""Silver layer: give every sensor interval a block ID, and link today's live bays to the same blocks.

The forecasting unit is the 2019 street block (street + two cross streets), because that's
where the training history lives. Today's road segments are mapped into those blocks
(one block can be several segments, see parking_pulse.blocks), and live bays reach a block
through their segment.

Inputs
    bronze/sensor_history_2019          from backfill_2019.py
    data/raw/on-street-parking-bays.csv City of Melbourne bays dataset (today's road segments)
    bronze/sensor_events                live feed (optional, used only for the coverage report)

Outputs (under $LAKE_PATH/silver)
    dim_segment              one row per road segment: description, location, bay counts
    block_map_2019           one row per 2019 block: block_id, name, match type, segment count
    block_segments           block_id -> today's road_segment_id (one-to-many)
    dim_kerbside             live KerbsideID -> road segment -> block_id
    sensor_intervals_2019    usable 2019 intervals with block_id, partitioned by arrival_date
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

from parking_pulse.blocks import Segment, block_name, build_segments, match_blocks

LAKE = os.getenv("LAKE_PATH", "/data/lake")
BAYS_CSV = os.getenv("BAYS_CSV", "/data/raw/on-street-parking-bays.csv")
HISTORY = f"{LAKE}/bronze/sensor_history_2019"
LIVE = f"{LAKE}/bronze/sensor_events"
SILVER = f"{LAKE}/silver"
REPORTS = Path(f"{LAKE}/_reports")

BLOCK_COLUMNS = ["street_name", "between_street1", "between_street2"]

DIM_SEGMENT_COLUMNS = ["road_segment_id", "description", "lat", "lon", "n_bays", "n_sensor_bays", "block_key"]
DIM_SEGMENT_SCHEMA = (
    "road_segment_id int, description string, lat double, lon double, "
    "n_bays int, n_sensor_bays int, block_key string"
)
BLOCK_MAP_COLUMNS = [*BLOCK_COLUMNS, "block_id", "block_name", "rows", "n_segments", "match_type"]
BLOCK_MAP_SCHEMA = (
    "street_name string, between_street1 string, between_street2 string, block_id string, "
    "block_name string, rows long, n_segments int, match_type string"
)
BLOCK_SEGMENTS_SCHEMA = "block_id string, road_segment_id int, match_type string"
DIM_KERBSIDE_SCHEMA = "kerbside_id string, road_segment_id int, block_id string"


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


def build_segment_dims(bays: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[Segment], dict]:
    """Road-segment table, kerbside -> segment table, and parsed segments for matching."""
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
    kerbside_segment = (
        kerbside.drop_duplicates("KerbsideID")
        .rename(columns={"KerbsideID": "kerbside_id", "RoadSegmentID": "road_segment_id"})
        .reset_index(drop=True)
    )

    stats = {
        "segments_total": int(dim_segment.shape[0]),
        "segments_street_blocks": len(segments),  # the rest are intersections and laneways
        "kerbsides_with_segment": int(kerbside_segment.shape[0]),
        "kerbside_segment_conflicts": conflicts,
    }
    return dim_segment, kerbside_segment, segments, stats


def build_block_tables(
    history_blocks: pd.DataFrame, segments: list[Segment]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """history_blocks: distinct 2019 (street_name, between_street1, between_street2, rows).

    Returns (block_map, block_segments). Several raw 2019 spellings can share a block_id.
    """
    triples = list(history_blocks[BLOCK_COLUMNS].itertuples(index=False, name=None))
    matches = match_blocks(triples, segments)

    block_map = history_blocks.copy()
    block_map["block_id"] = [m.block_id for m in matches]
    block_map["block_name"] = [block_name(m.block_id) if m.block_id else None for m in matches]
    block_map["n_segments"] = [len(m.segment_ids) for m in matches]
    block_map["match_type"] = [m.match_type for m in matches]

    links = {(m.block_id, seg_id, m.match_type) for m in matches for seg_id in m.segment_ids}
    block_segments = pd.DataFrame(sorted(links), columns=["block_id", "road_segment_id", "match_type"])
    return block_map, block_segments


def build_dim_kerbside(
    kerbside_segment: pd.DataFrame, block_segments: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Live kerbside -> segment -> block. Returns the table and how many segments sit in 2+ blocks."""
    seg_block = block_segments[["road_segment_id", "block_id"]].drop_duplicates()
    multi = int(seg_block["road_segment_id"].duplicated().sum())
    seg_block = seg_block.drop_duplicates("road_segment_id")  # keep the first block for shared segments
    dim = kerbside_segment.merge(seg_block, on="road_segment_id", how="left")
    return dim[["kerbside_id", "road_segment_id", "block_id"]], multi


# ---------------------------------------------------------------- big table (Spark)


def attach_blocks(history: DataFrame, block_map: DataFrame) -> DataFrame:
    """Usable 2019 intervals + block_id. block_map is tiny, so it's broadcast."""
    cond = [history[c].eqNullSafe(block_map[c]) for c in BLOCK_COLUMNS]
    joined = history.filter(F.col("is_usable")).join(
        F.broadcast(block_map.select(*BLOCK_COLUMNS, "block_id", "match_type")), cond, "left"
    )
    return joined.select(
        F.col("street_marker").alias("bay_id"),  # sensors were swapped mid-year; the marker is the bay
        "device_id",
        "block_id",
        F.coalesce(F.col("match_type"), F.lit("unparseable")).alias("match_type"),
        F.col("match_type").isin("exact", "chain").alias("block_matched"),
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
    dim_segment, kerbside_segment, segments, stats = build_segment_dims(load_bays(BAYS_CSV))

    history = spark.read.parquet(HISTORY)
    print("Finding distinct 2019 street blocks...")
    history_blocks = (
        history.filter(F.col("is_usable")).groupBy(*BLOCK_COLUMNS).count().withColumnRenamed("count", "rows")
    ).toPandas()
    block_map, block_segments = build_block_tables(history_blocks, segments)
    dim_kerbside, segments_in_multiple_blocks = build_dim_kerbside(kerbside_segment, block_segments)

    block_map_sdf = to_spark(spark, block_map[BLOCK_MAP_COLUMNS], BLOCK_MAP_SCHEMA)
    small_tables = {
        "dim_segment": to_spark(spark, dim_segment[DIM_SEGMENT_COLUMNS], DIM_SEGMENT_SCHEMA),
        "block_map_2019": block_map_sdf,
        "block_segments": to_spark(spark, block_segments, BLOCK_SEGMENTS_SCHEMA),
        "dim_kerbside": to_spark(spark, dim_kerbside, DIM_KERBSIDE_SCHEMA),
    }
    for name, table in small_tables.items():
        table.coalesce(1).write.mode("overwrite").parquet(f"{SILVER}/{name}")

    print("Writing silver intervals...")
    (
        attach_blocks(history, block_map_sdf)
        .repartition("arrival_date")
        .write.mode("overwrite")
        .partitionBy("arrival_date")
        .parquet(f"{SILVER}/sensor_intervals_2019")
    )

    # ---- report
    total_rows = int(block_map["rows"].sum())
    matched = block_map["match_type"].isin(["exact", "chain"])
    by_type = block_map.groupby("match_type").agg(spellings=("rows", "size"), rows=("rows", "sum"))
    summary = {
        **stats,
        "block_spellings_2019": int(len(block_map)),
        "blocks_2019": int(block_map["block_id"].nunique()),
        "blocks_matched": int(block_map.loc[matched, "block_id"].nunique()),
        "row_match_rate": round(float(block_map.loc[matched, "rows"].sum() / total_rows), 4),
        "segments_used": int(block_segments["road_segment_id"].nunique()),
        "segments_in_multiple_blocks": segments_in_multiple_blocks,
        "by_match_type": {
            k: {"spellings": int(v.spellings), "rows": int(v.rows)} for k, v in by_type.iterrows()
        },
    }

    if Path(LIVE).exists():
        live_ids = set(spark.read.parquet(LIVE).select("kerbside_id").distinct().toPandas()["kerbside_id"])
        live = dim_kerbside[dim_kerbside["kerbside_id"].isin(live_ids)]
        summary["live_kerbsides"] = len(live_ids)
        summary["live_kerbsides_with_segment"] = int(live.shape[0])
        summary["live_kerbsides_with_block"] = int(live["block_id"].notna().sum())
        summary["live_blocks_covered"] = int(live["block_id"].nunique())

    summary["runtime_s"] = round(time.time() - started)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "silver_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    unmatched = block_map[~matched].sort_values("rows", ascending=False)
    unmatched.to_csv(REPORTS / "silver_unmatched_blocks.csv", index=False)

    print("\n=== SILVER SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nTop unmatched blocks (full list in {REPORTS / 'silver_unmatched_blocks.csv'}):")
    cols = [*BLOCK_COLUMNS, "rows", "match_type"]
    print(unmatched[cols].head(15).to_string(index=False) if len(unmatched) else "  none")
    spark.stop()


if __name__ == "__main__":
    main()
