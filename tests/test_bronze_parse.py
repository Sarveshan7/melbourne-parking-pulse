"""Checks the Spark parsing logic on a static DataFrame (no Kafka needed)."""

import json

import pytest

pytest.importorskip("pyspark")
from bronze_stream import parse_events  # noqa: E402

pytestmark = pytest.mark.spark


def test_parse_events_types_and_drops_malformed(spark):
    good = {
        "kerbside_id": "22915",
        "status": "occupied",
        "status_ts": "2026-11-27T04:02:13+00:00",
        "last_updated": "2026-11-27T04:10:21+00:00",
        "zone_number": 7550,
        "lat": -37.81,
        "lon": 144.96,
        "ingested_at": "2026-11-27T04:11:00+00:00",
    }
    rows = [
        (bytearray(json.dumps(good).encode()),),
        (bytearray(b"not json"),),
        (bytearray(json.dumps({**good, "status_ts": None}).encode()),),
    ]
    kafka_like = spark.createDataFrame(rows, "value binary").selectExpr(
        "value", "current_timestamp() AS timestamp"
    )

    # Format inside Spark so the check doesn't depend on the test machine's timezone.
    out = parse_events(kafka_like).selectExpr(
        "kerbside_id", "status", "zone_number", "CAST(event_date AS STRING) AS event_date",
        "date_format(event_ts, 'yyyy-MM-dd HH:mm:ss') AS event_ts",
    ).collect()
    assert len(out) == 1
    row = out[0]
    assert (row.kerbside_id, row.status, row.zone_number) == ("22915", "occupied", 7550)
    assert row.event_date == "2026-11-27"
    assert row.event_ts == "2026-11-27 04:02:13"
