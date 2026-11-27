"""Runtime configuration, read from environment variables so the same code runs
locally, in Docker Compose and in CI."""

from __future__ import annotations

import os
from dataclasses import dataclass

SENSOR_DATASET = "on-street-parking-bay-sensors"
DEFAULT_API_BASE = "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets"


@dataclass(frozen=True)
class Settings:
    api_base: str = os.getenv("COM_API_BASE", DEFAULT_API_BASE)
    api_key: str | None = os.getenv("COM_API_KEY") or None  # optional, raises rate limits
    poll_seconds: int = int(os.getenv("POLL_SECONDS", "60"))
    http_timeout: int = int(os.getenv("HTTP_TIMEOUT", "30"))
    kafka_bootstrap: str = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
    sensor_topic: str = os.getenv("SENSOR_TOPIC", "parking.sensor.events")

    @property
    def sensor_export_url(self) -> str:
        return f"{self.api_base}/{SENSOR_DATASET}/exports/json"


settings = Settings()
