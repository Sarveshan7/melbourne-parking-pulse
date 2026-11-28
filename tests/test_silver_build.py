"""Silver build on tiny in-memory data: bays CSV -> dims -> block map -> intervals with segment IDs."""

import pandas as pd
import pytest

pytest.importorskip("pyspark")
from silver_build import (  # noqa: E402
    BLOCK_MAP_COLUMNS,
    BLOCK_MAP_SCHEMA,
    attach_segments,
    build_block_map,
    build_dims,
    load_bays,
    to_spark,
)

BAYS_CSV = """RoadSegmentID,KerbsideID,RoadSegmentDescription,Latitude,Longitude,LastUpdated,Location
20142,51001,Bourke Street between Russell Street and Exhibition Street,-37.8130,144.9690,2025-09-03,x
20142,51002,Bourke Street between Russell Street and Exhibition Street,-37.8132,144.9692,2025-09-03,x
20142,,Bourke Street between Russell Street and Exhibition Street,-37.8131,144.9691,2025-09-03,x
20143,51003,Bourke Street between Exhibition Street and Spring Street,-37.8120,144.9720,2025-09-03,x
20150,51004,Lonsdale Street between Swanston Street and Russell Street,-37.8110,144.9660,2025-09-03,x
30000,51005,Docklands Drive,-37.8150,144.9400,2025-09-03,x
"""


@pytest.fixture(scope="module")
def dims(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "bays.csv"
    path.write_text(BAYS_CSV, encoding="utf-8")
    return build_dims(load_bays(str(path)))


def test_dims(dims):
    dim_segment, dim_kerbside, segments, stats = dims
    seg = dim_segment.set_index("road_segment_id")
    assert seg.loc[20142, "n_bays"] == 3
    assert seg.loc[20142, "n_sensor_bays"] == 2
    assert pd.isna(seg.loc[30000, "block_key"])  # "Docklands Drive" has no cross streets
    assert stats == {
        "segments_total": 4,
        "segments_parseable": 3,
        "kerbsides_with_segment": 5,
        "kerbside_segment_conflicts": 0,
    }
    assert dim_kerbside.set_index("kerbside_id").loc["51001", "road_segment_id"] == 20142


def test_attach_segments_end_to_end(spark, dims):
    _, _, segments, _ = dims
    cols = (
        "street_marker string, device_id int, arrival_ts timestamp, departure_ts timestamp, duration_s long, "
        "vehicle_present boolean, in_violation boolean, sign string, side_of_street_code string, "
        "area_name string, street_name string, between_street1 string, between_street2 string, "
        "flag_zero_length boolean, flag_duration_mismatch boolean, flag_dst_ambiguous boolean, "
        "is_usable boolean, arrival_date date"
    )
    base = [None, 1, None, None, 60, True, False, None, "N", "Area", None, None, None, False, False, False]
    rows = [
        # exact match, cross streets reversed
        ("A1", *base[1:10], "BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET", *base[13:], True, None),
        # unusable row is dropped from silver
        ("A2", *base[1:10], "BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET", *base[13:], False, None),
        # no candidate segment
        ("B1", *base[1:10], "NOWHERE STREET", "A STREET", "B STREET", *base[13:], True, None),
    ]
    history = spark.createDataFrame(rows, cols)

    history_blocks = (
        history.filter("is_usable").groupBy("street_name", "between_street1", "between_street2").count()
        .withColumnRenamed("count", "rows").toPandas()
    )
    block_map = build_block_map(history_blocks, segments)
    block_map_sdf = to_spark(spark, block_map[BLOCK_MAP_COLUMNS], BLOCK_MAP_SCHEMA)

    out = {r.bay_id: r for r in attach_segments(history, block_map_sdf).collect()}
    assert set(out) == {"A1", "B1"}
    assert (out["A1"].road_segment_id, out["A1"].match_type) == (20142, "exact")
    assert (out["B1"].road_segment_id, out["B1"].match_type) == (None, "no_candidate")
