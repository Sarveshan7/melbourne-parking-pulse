import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from parking_pulse.ingest.events import ChangeDetector, normalise

FIXTURE = Path(__file__).parent / "fixtures" / "sensor_snapshot.json"
NOW = datetime(2026, 11, 27, 4, 11, tzinfo=UTC)


@pytest.fixture
def snapshot() -> list[dict]:
    return json.loads(FIXTURE.read_text())


def test_normalise_maps_status_and_types(snapshot):
    event = normalise(snapshot[0], ingested_at=NOW)
    assert event is not None
    assert event.kerbside_id == "22915"
    assert event.status == "occupied"
    assert event.status_ts == "2026-11-27T04:02:13+00:00"
    assert event.zone_number == 7550
    assert (event.lat, event.lon) == (-37.8105, 144.9612)
    assert event.ingested_at == NOW.isoformat()


def test_normalise_handles_z_suffix_and_missing_location(snapshot):
    event = normalise(snapshot[2], ingested_at=NOW)
    assert event is not None
    assert event.status == "vacant"
    assert event.status_ts == "2026-11-27T04:08:02+00:00"
    assert event.zone_number is None
    assert event.lat is None and event.lon is None


@pytest.mark.parametrize("index", [3, 4, 5], ids=["empty-timestamp", "unknown-status", "no-bay-id"])
def test_normalise_rejects_unusable_records(snapshot, index):
    assert normalise(snapshot[index], ingested_at=NOW) is None


def test_naive_timestamp_is_treated_as_utc():
    record = {"kerbsideid": 1, "status_description": "Present", "status_timestamp": "2026-11-27T04:02:13"}
    event = normalise(record, ingested_at=NOW)
    assert event is not None and event.status_ts == "2026-11-27T04:02:13+00:00"


def test_change_detector_emits_only_new_status_timestamps(snapshot):
    events = [e for e in (normalise(r, ingested_at=NOW) for r in snapshot) if e]
    detector = ChangeDetector()

    first = list(detector.changes(events))
    assert len(first) == 3  # every valid bay is new on the first poll

    assert list(detector.changes(events)) == []  # unchanged snapshot -> nothing sent

    updated = dict(snapshot[1], status_description="Present", status_timestamp="2026-11-27T04:12:00+00:00")
    changed = list(detector.changes([normalise(updated, ingested_at=NOW)]))
    assert [e.kerbside_id for e in changed] == ["22916"]
    assert changed[0].status == "occupied"


def test_change_detector_ignores_stale_replays(snapshot):
    detector = ChangeDetector()
    fresh = normalise(snapshot[0], ingested_at=NOW)
    stale = normalise(dict(snapshot[0], status_timestamp="2026-11-27T03:00:00+00:00"), ingested_at=NOW)
    assert len(list(detector.changes([fresh]))) == 1
    assert list(detector.changes([stale])) == []
