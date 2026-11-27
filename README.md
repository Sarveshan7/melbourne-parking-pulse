# Melbourne Parking Pulse

![CI](https://github.com/Sarveshan7/melbourne-parking-pulse/actions/workflows/ci.yml/badge.svg)

**Real-time on-street parking availability for the City of Melbourne, with short-term occupancy forecasts.**

Melbourne's CBD has thousands of in-ground parking sensors that publish whether each bay is occupied. Showing a driver what's free *right now* is of limited use, because by the time they arrive the bay may be gone. This project streams the live sensor feed, builds a clean event history, and forecasts how many bays will be free in each street over the next 15–60 minutes.

> 🚧 **Status:** work in progress. Ingestion → Kafka → bronze layer → live map works. Modelling and the forecast dashboard are next (see [Roadmap](#roadmap)).

## Architecture

```mermaid
flowchart LR
    API["City of Melbourne<br/>sensor API"] -->|poll every 60s,<br/>emit changes only| P[Poller<br/>Python]
    P -->|key = bay id| K[(Kafka<br/>parking.sensor.events)]
    K --> B[Spark Structured Streaming<br/>bronze: parse, event-time<br/>watermark, de-dup]
    B --> L1[(Bronze<br/>Parquet by date)]
    L1 --> S[Silver / Gold<br/>bay sessions, street<br/>occupancy per 15 min]
    H[(2019 historical<br/>42.7M events)] --> S
    S --> M[Spark MLlib<br/>occupancy forecast]
    M --> D[Streamlit<br/>live map + forecasts]
    L1 --> D
```

| Layer | Tech | Notes |
|---|---|---|
| Ingest | Python, `requests`, `kafka-python` | Retries with backoff, only sends bays whose status changed, keyed by bay so ordering is kept per bay |
| Stream | Kafka (KRaft, single node) | Runs locally in Docker |
| Bronze | Spark 4 Structured Streaming | **Event-time** watermark on the sensor timestamp, `dropDuplicatesWithinWatermark`, Parquet partitioned by date |
| Silver/Gold | Spark | *Planned:* arrival→departure sessions, 15-min occupancy per street segment |
| Model | Spark MLlib | *Planned:* time-based train/test split, compared against a naive "same time last week" baseline |
| Serve | Streamlit | Live bay map now, forecasts next |

## Quickstart

Requirements: Docker Desktop (or Docker Engine + Compose v2.24+).

```bash
git clone https://github.com/Sarveshan7/melbourne-parking-pulse.git
cd melbourne-parking-pulse
cp .env.example .env        # optional: tweak poll interval, add API key
docker compose up --build
```

- Dashboard: http://localhost:8501 (bays appear after the first poll and bronze trigger, about 1–2 min)
- Spark UI: http://localhost:4040

Check the API without Docker or Kafka:

```bash
make install
.venv/bin/python -m parking_pulse.ingest.poller --once --dry-run | head
```

## Project structure

```
├── src/parking_pulse/
│   ├── config.py            # env-based settings
│   └── ingest/
│       ├── events.py        # pure functions: normalise records, change detection
│       └── poller.py        # API polling loop → Kafka
├── spark/jobs/
│   └── bronze_stream.py     # Kafka → bronze Parquet (event time, de-dup)
├── dashboard/app.py         # Streamlit live map
├── tests/                   # pytest: ingestion logic + Spark parsing
├── docker/Dockerfile        # one image for poller, Spark and dashboard
├── docker-compose.yml       # Kafka + poller + Spark + dashboard
└── .github/workflows/ci.yml # lint, tests, compose validation
```

## Design decisions

- **Change detection at the edge.** Each API call returns a full snapshot of every bay. Most bays don't change between 60-second polls, so sending only changed bays keeps Kafka traffic small and makes each message a real *event*. (I'll measure the reduction and report it under Results.)
- **Event time, not arrival time.** The City's relay network can delay updates. Windowing and de-duplication use the sensor's own `status_timestamp`, so a late update lands in the right window.
- **Idempotent bronze.** The poller re-sends a full snapshot after a restart. Spark de-duplicates on `(kerbside_id, event_ts)` within the watermark, so restarts don't double-count.
- **Testable core.** Parsing and change detection are pure functions with unit tests. The Spark parsing logic is tested on a static DataFrame, without Kafka.

## Roadmap

- [x] Poller with retries, change detection and Kafka publishing
- [x] Bronze streaming job (event-time watermark, de-dup, partitioned Parquet)
- [x] Live bay map
- [x] CI: lint, unit tests, Spark tests, compose validation
- [ ] Backfill: load the 2019 historical sensor data (42.7M events) into bronze
- [ ] Silver: arrival/departure sessions, data-quality checks (negative or implausible durations, stuck sensors)
- [ ] Gold: occupancy per street segment per 15 min, joined with bay locations
- [ ] Model: MLlib GBT forecasting free bays 15/30/60 min ahead, time-based split, baseline comparison
- [ ] Streaming inference + forecast map and shortage alerts
- [ ] Results section, architecture diagram, demo GIF

## Results

*Coming soon:* model metrics against the baseline, pipeline throughput and latency.

## Data quality findings

A snapshot of the live feed on 27 Nov 2026 (6,324 bays) showed many sensors no longer report:

| Last status change | Bays | Share |
|---|---|---|
| 2026 | 4,931 | 78% |
| 2025 | 905 | 14% |
| 2022–2024 | 488 | 8% |

Only 3,678 bays (58%) changed status in the previous 7 days. The API still returns dead sensors with their last
known status, so a bay that last reported in 2023 looks "vacant" today.

**Decision:** bays with no status change for more than 7 days are flagged as stale and excluded from
occupancy figures (configurable via `STALE_AFTER_HOURS`). In the CBD, a working sensor on a time-limited bay
changes status several times a day, so a week of silence almost certainly means a fault.

## Data & attribution

- [On-street Parking Bay Sensors](https://data.melbourne.vic.gov.au/explore/dataset/on-street-parking-bay-sensors/), City of Melbourne Open Data, CC BY 4.0
- [On-street Car Parking Sensor Data – 2019](https://data.melbourne.vic.gov.au/explore/dataset/on-street-car-parking-sensor-data-2019/), City of Melbourne Open Data, CC BY

This project is not affiliated with the City of Melbourne. Sensor data can be delayed or unavailable during network outages.

## License

[MIT](LICENSE)
