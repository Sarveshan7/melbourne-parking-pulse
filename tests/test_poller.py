import json
from pathlib import Path

import pytest

from parking_pulse.config import Settings
from parking_pulse.ingest.events import ChangeDetector
from parking_pulse.ingest.poller import fetch_snapshot, poll_once

FIXTURE = Path(__file__).parent / "fixtures" / "sensor_snapshot.json"


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params, timeout))
        return FakeResponse(self.payload)


def test_poll_once_counts_and_sends_only_changes():
    session = FakeSession(json.loads(FIXTURE.read_text()))
    sent = []
    detector = ChangeDetector()
    cfg = Settings()

    stats = poll_once(session, cfg, detector, sent.append)
    assert stats == {"fetched": 6, "rejected": 3, "sent": 3}
    assert {e.kerbside_id for e in sent} == {"22915", "22916", "60113"}

    stats = poll_once(session, cfg, detector, sent.append)
    assert stats["sent"] == 0
    assert session.calls[0][0].endswith("/on-street-parking-bay-sensors/exports/json")


def test_fetch_snapshot_rejects_non_list_payload():
    with pytest.raises(ValueError):
        fetch_snapshot(FakeSession({"error": "rate limited"}), Settings())
