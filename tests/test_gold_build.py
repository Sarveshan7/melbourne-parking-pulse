"""Gold occupancy maths on hand-calculated examples."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("pyspark")
from gold_build import explode_to_slots, per_bay_slot, per_block_slot  # noqa: E402

pytestmark = pytest.mark.spark

SCHEMA = "bay_id string, block_id string, arrival_ts timestamp, departure_ts timestamp, " \
         "duration_s long, vehicle_present boolean"


def ts(hhmm: str) -> datetime:
    """A UTC instant on 1 Mar 2019 (any day works; slots are aligned on the epoch)."""
    h, m = map(int, hhmm.split(":"))
    return datetime(2019, 3, 1, h, m, tzinfo=UTC)


def interval(bay, block, start, end, present):
    a, b = ts(start), ts(end)
    return (bay, block, a, b, int((b - a).total_seconds()), present)


@pytest.fixture(scope="module")
def occupancy(spark):
    original = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "UTC")  # makes slot_start easy to read in asserts
    rows = [
        # Bay X: occupied 10:05-10:20, then vacant 10:20-10:45
        interval("X", "B1", "10:05", "10:20", True),
        interval("X", "B1", "10:20", "10:45", False),
        # Bay Y: occupied for the whole hour 10:00-11:00
        interval("Y", "B1", "10:00", "11:00", True),
        # Bay Z (block B2): two overlapping 'occupied' records for the same slot (sensor swap)
        interval("Z", "B2", "10:00", "10:15", True),
        interval("Z", "B2", "10:00", "10:15", True),
        # Ignored: no block, and zero length
        interval("N", None, "10:00", "10:15", True),
        interval("Q", "B1", "10:30", "10:30", True),
    ]
    intervals = spark.createDataFrame(rows, SCHEMA)
    bay_slots = per_bay_slot(explode_to_slots(intervals))
    result = per_block_slot(bay_slots).selectExpr(
        "block_id", "date_format(slot_start, 'HH:mm') AS slot", "bays_reporting", "occupied_bays",
        "free_bays", "occupancy_rate", "bays_seen",
    ).collect()
    overlaps = bay_slots.filter("overlapping").count()
    spark.conf.set("spark.sql.session.timeZone", original)
    return {(r.block_id, r.slot): r for r in result}, overlaps


def test_slots_created_only_where_intervals_overlap(occupancy):
    rows, _ = occupancy
    assert sorted(k for k in rows if k[0] == "B1") == [
        ("B1", "10:00"), ("B1", "10:15"), ("B1", "10:30"), ("B1", "10:45"),
    ]
    assert all(k[0] in ("B1", "B2") for k in rows)  # no-block and zero-length rows ignored


def test_time_weighted_occupancy(occupancy):
    rows, _ = occupancy
    # 10:00 slot: X observed 600 s (occupied), Y 900 s (occupied)
    r = rows[("B1", "10:00")]
    assert (r.bays_reporting, r.occupied_bays, r.free_bays, r.bays_seen) == (1.667, 1.667, 0.0, 2)

    # 10:15 slot: X occupied 300 s + vacant 600 s = observed 900; Y occupied 900
    r = rows[("B1", "10:15")]
    assert (r.bays_reporting, r.occupied_bays, r.free_bays) == (2.0, 1.333, 0.667)
    assert r.occupancy_rate == pytest.approx(1.333 / 2, abs=1e-3)

    # 10:30 slot: X vacant 900 s, Y occupied 900 s -> one of two bays free
    r = rows[("B1", "10:30")]
    assert (r.bays_reporting, r.occupied_bays, r.free_bays, r.occupancy_rate) == (2.0, 1.0, 1.0, 0.5)

    # 10:45 slot: only Y reporting (X's last interval ended at 10:45)
    r = rows[("B1", "10:45")]
    assert (r.bays_reporting, r.occupied_bays, r.bays_seen) == (1.0, 1.0, 1)


def test_overlapping_records_are_capped(occupancy):
    rows, overlaps = occupancy
    r = rows[("B2", "10:00")]
    assert (r.bays_reporting, r.occupied_bays) == (1.0, 1.0)  # not 2 bays
    assert overlaps == 1
