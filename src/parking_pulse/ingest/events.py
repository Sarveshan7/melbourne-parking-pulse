"""Pure functions that turn raw City of Melbourne sensor records into clean events.

Kept free of network and Kafka code so it can be unit tested in isolation.

Raw record shape (Opendatasoft export of `on-street-parking-bay-sensors`):
    {
        "lastupdated": "2026-11-27T04:10:21+00:00",
        "status_timestamp": "2026-11-27T04:02:13+00:00",
        "zone_number": 7550,
        "status_description": "Present" | "Unoccupied",
        "kerbsideid": 22915,
        "location": {"lon": 144.96, "lat": -37.81}
    }
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

STATUS_MAP = {"present": "occupied", "unoccupied": "vacant"}


@dataclass(frozen=True)
class SensorEvent:
    kerbside_id: str
    status: str  # "occupied" | "vacant"
    status_ts: str  # event time, ISO-8601 UTC
    last_updated: str | None  # when the City's relay last refreshed the record
    zone_number: int | None
    lat: float | None
    lon: float | None
    ingested_at: str  # processing time, ISO-8601 UTC

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_ts(value: object) -> str | None:
    """Normalise a timestamp string to ISO-8601 UTC, or None if unparseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        ts = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:  # the API returns UTC; be explicit if the offset is missing
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC).isoformat()


def _to_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _to_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def normalise(record: dict, ingested_at: datetime | None = None) -> SensorEvent | None:
    """Convert one raw API record into a SensorEvent.

    Returns None for records that can't be used: no bay id, unknown status,
    or no valid event timestamp. Callers count these as rejects.
    """
    kerbside_id = record.get("kerbsideid")
    status = STATUS_MAP.get(str(record.get("status_description", "")).strip().lower())
    status_ts = _parse_ts(record.get("status_timestamp"))
    if kerbside_id in (None, "") or status is None or status_ts is None:
        return None

    location = record.get("location") or {}
    now = (ingested_at or datetime.now(UTC)).astimezone(UTC)
    return SensorEvent(
        kerbside_id=str(kerbside_id),
        status=status,
        status_ts=status_ts,
        last_updated=_parse_ts(record.get("lastupdated")),
        zone_number=_to_int(record.get("zone_number")),
        lat=_to_float(location.get("lat")),
        lon=_to_float(location.get("lon")),
        ingested_at=now.isoformat(),
    )


class ChangeDetector:
    """Emits an event only when a bay's status timestamp changes.

    The API returns a full snapshot of every bay on each poll. Without this,
    the stream would repeat thousands of unchanged rows every minute.
    State is in memory, so a restart re-emits one full snapshot; the
    Spark job de-duplicates on (kerbside_id, status_ts) so this is safe.
    """

    def __init__(self) -> None:
        self._last_seen: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._last_seen)

    def changes(self, events: Iterable[SensorEvent]) -> Iterator[SensorEvent]:
        for event in events:
            previous = self._last_seen.get(event.kerbside_id)
            if previous is None or event.status_ts > previous:
                self._last_seen[event.kerbside_id] = event.status_ts
                yield event
