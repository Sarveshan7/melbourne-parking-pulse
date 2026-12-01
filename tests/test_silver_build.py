"""Silver build on tiny in-memory data: bays CSV -> dims -> blocks -> intervals with block IDs."""

import pandas as pd
import pytest

pytest.importorskip("pyspark")
from silver_build import (  # noqa: E402
    BLOCK_MAP_COLUMNS,
    BLOCK_MAP_SCHEMA,
    attach_blocks,
    build_block_tables,
    build_dim_kerbside,
    build_segment_dims,
    load_bays,
    to_spark,
)

BAYS_CSV = """RoadSegmentID,KerbsideID,RoadSegmentDescription,Latitude,Longitude,LastUpdated,Location
20142,51001,Bourke Street between Russell Street and Exhibition Street,-37.8130,144.9690,2025-09-03,x
20142,51002,Bourke Street between Russell Street and Exhibition Street,-37.8132,144.9692,2025-09-03,x
20142,,Bourke Street between Russell Street and Exhibition Street,-37.8131,144.9691,2025-09-03,x
22050,51010,City Road between Power Street and Balston Street,-37.8250,144.9620,2025-09-03,x
22048,51011,City Road between Balston Street and Kings Way,-37.8255,144.9600,2025-09-03,x
20028,51020,La Trobe Street between William Street and King Street,-37.8100,144.9560,2025-09-03,x
30000,51030,Intersection of Lygon Street and Pelham Street,-37.8050,144.9660,2025-09-03,x
"""

HISTORY_BLOCKS = pd.DataFrame(
    [
        ("BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET", 100),  # exact (order reversed)
        ("Bourke St", "Russell St", "Exhibition St", 5),  # same block, different spelling
        ("CITY ROAD", "KINGS WAY", "POWER STREET", 50),  # chain of 2 segments
        ("LA TROBE STREET", "WILLIAM STREET", "QUEEN STREET", 30),  # gap: no_path
    ],
    columns=["street_name", "between_street1", "between_street2", "rows"],
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "bays.csv"
    path.write_text(BAYS_CSV, encoding="utf-8")
    dim_segment, kerbside_segment, segments, stats = build_segment_dims(load_bays(str(path)))
    block_map, block_segments = build_block_tables(HISTORY_BLOCKS, segments)
    dim_kerbside, multi = build_dim_kerbside(kerbside_segment, block_segments)
    return dim_segment, stats, block_map, block_segments, dim_kerbside, multi


def test_segment_dims(built):
    dim_segment, stats, *_ = built
    seg = dim_segment.set_index("road_segment_id")
    assert (seg.loc[20142, "n_bays"], seg.loc[20142, "n_sensor_bays"]) == (3, 2)
    assert pd.isna(seg.loc[30000, "block_key"])  # an intersection, not a block
    assert stats["segments_street_blocks"] == 4 and stats["kerbsides_with_segment"] == 6


def test_block_map_and_segments(built):
    _, _, block_map, block_segments, _, multi = built
    types = dict(zip(block_map["block_id"], block_map["match_type"], strict=True))
    assert types["BOURKE STREET|EXHIBITION STREET|RUSSELL STREET"] == "exact"
    assert types["CITY ROAD|KINGS WAY|POWER STREET"] == "chain"
    assert types["LA TROBE STREET|QUEEN STREET|WILLIAM STREET"] == "no_path"
    assert block_map["block_id"].nunique() == 3  # two spellings of Bourke St share one block

    city = block_segments[block_segments["block_id"] == "CITY ROAD|KINGS WAY|POWER STREET"]
    assert sorted(city["road_segment_id"]) == [22048, 22050]
    assert multi == 0


def test_live_kerbsides_reach_blocks_through_segments(built):
    *_, dim_kerbside, _ = built
    k = dim_kerbside.set_index("kerbside_id")["block_id"]
    assert k["51001"] == "BOURKE STREET|EXHIBITION STREET|RUSSELL STREET"
    assert k["51011"] == "CITY ROAD|KINGS WAY|POWER STREET"
    assert pd.isna(k["51020"])  # La Trobe William-King isn't part of any matched 2019 block


def test_attach_blocks(spark, built):
    _, _, block_map, *_ = built
    block_map_sdf = to_spark(spark, block_map[BLOCK_MAP_COLUMNS], BLOCK_MAP_SCHEMA)
    cols = (
        "street_marker string, device_id int, arrival_ts timestamp, departure_ts timestamp, duration_s long, "
        "vehicle_present boolean, in_violation boolean, sign string, side_of_street_code string, "
        "area_name string, street_name string, between_street1 string, between_street2 string, "
        "flag_zero_length boolean, flag_duration_mismatch boolean, flag_dst_ambiguous boolean, "
        "is_usable boolean, arrival_date date"
    )
    mid = [1, None, None, 60, True, False, None, "N", "Area"]
    tail = [False, False, False]
    rows = [
        ("A1", *mid, "Bourke St", "Russell St", "Exhibition St", *tail, True, None),
        ("A2", *mid, "BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET", *tail, False, None),  # unusable
        ("C1", *mid, "CITY ROAD", "KINGS WAY", "POWER STREET", *tail, True, None),
        ("L1", *mid, "LA TROBE STREET", "WILLIAM STREET", "QUEEN STREET", *tail, True, None),
    ]
    out = {r.bay_id: r for r in attach_blocks(spark.createDataFrame(rows, cols), block_map_sdf).collect()}
    assert set(out) == {"A1", "C1", "L1"}
    bourke = "BOURKE STREET|EXHIBITION STREET|RUSSELL STREET"
    assert (out["A1"].block_id, out["A1"].block_matched) == (bourke, True)
    assert (out["C1"].match_type, out["C1"].block_matched) == ("chain", True)
    assert (out["L1"].match_type, out["L1"].block_matched) == ("no_path", False)
