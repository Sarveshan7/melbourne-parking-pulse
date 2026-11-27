"""Poll the City of Melbourne live parking sensor API and publish changes to Kafka.

Run:
    python -m parking_pulse.ingest.poller            # loop forever
    python -m parking_pulse.ingest.poller --once     # one poll, useful for testing
    python -m parking_pulse.ingest.poller --dry-run  # print events instead of sending
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from collections.abc import Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from parking_pulse.config import Settings, settings
from parking_pulse.ingest.events import ChangeDetector, SensorEvent, normalise

log = logging.getLogger("poller")


def build_session() -> requests.Session:
    """HTTP session with retries and backoff for transient API failures."""
    retry = Retry(
        total=5,
        backoff_factor=2,  # 2s, 4s, 8s, ...
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "melbourne-parking-pulse/0.1 (portfolio project)"
    return session


def fetch_snapshot(session: requests.Session, cfg: Settings) -> list[dict]:
    """Download the full current sensor snapshot (a few thousand bays)."""
    params = {"apikey": cfg.api_key} if cfg.api_key else None
    resp = session.get(cfg.sensor_export_url, params=params, timeout=cfg.http_timeout)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list from the export endpoint, got {type(data).__name__}")
    return data


def make_kafka_sender(cfg: Settings) -> tuple[Callable[[SensorEvent], None], Callable[[], None]]:
    """Return (send, flush) functions bound to a Kafka producer."""
    from kafka import KafkaProducer  # imported lazily so tests and --dry-run don't need Kafka

    producer = KafkaProducer(
        bootstrap_servers=cfg.kafka_bootstrap,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        linger_ms=50,
        retries=5,
    )

    def send(event: SensorEvent) -> None:
        # Keyed by bay so every event for one bay lands on the same partition, in order.
        producer.send(cfg.sensor_topic, key=event.kerbside_id, value=event.to_dict())

    return send, producer.flush


def poll_once(
    session: requests.Session,
    cfg: Settings,
    detector: ChangeDetector,
    send: Callable[[SensorEvent], None],
) -> dict[str, int]:
    """One poll cycle. Returns counts for logging and monitoring."""
    raw = fetch_snapshot(session, cfg)
    events = [e for e in (normalise(r) for r in raw) if e is not None]
    sent = 0
    for event in detector.changes(events):
        send(event)
        sent += 1
    return {"fetched": len(raw), "rejected": len(raw) - len(events), "sent": sent}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--once", action="store_true", help="poll a single time and exit")
    parser.add_argument("--dry-run", action="store_true", help="print events instead of sending to Kafka")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.dry_run:
        def send(e: SensorEvent) -> None:
            print(json.dumps(e.to_dict()))

        def flush() -> None:
            return None
    else:
        send, flush = make_kafka_sender(settings)

    stopping = False

    def _stop(*_: object) -> None:
        nonlocal stopping
        stopping = True
        log.info("shutdown requested")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    session = build_session()
    detector = ChangeDetector()
    log.info(
        "polling %s every %ss -> topic %s",
        settings.sensor_export_url, settings.poll_seconds, settings.sensor_topic,
    )

    while not stopping:
        started = time.monotonic()
        try:
            stats = poll_once(session, settings, detector, send)
            flush()
            log.info("poll ok %s tracked_bays=%d", stats, len(detector))
        except (requests.RequestException, ValueError) as exc:
            # Keep running: the City's relay network has outages, the next poll may succeed.
            log.warning("poll failed: %s", exc)
        if args.once:
            break
        # Sleep in short steps so SIGTERM is handled promptly.
        while not stopping and time.monotonic() - started < settings.poll_seconds:
            time.sleep(1)


if __name__ == "__main__":
    main()
