"""Checks the Spark parsing logic on a static DataFrame (no Kafka needed)."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pyspark = pytest.importorskip("pyspark")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spark" / "jobs"))

from bronze_stream import parse_events  # noqa: E402

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark():
    # Spark runs on the JVM. Skip (not fail) on machines without Java,
    # e.g. Windows dev laptops; CI and Docker both have Java.
    if not shutil.which("java") and not os.environ.get("JAVA_HOME"):
        pytest.skip("Java not found: Spark tests run in CI and Docker")

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[1]")
        .appName("test-bronze")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()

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
