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

## Historical backfill (2019)

`spark/jobs/backfill_2019.py` loads the City's 2019 sensor history into the bronze layer. Run it with `docker compose run --rm --service-ports backfill-2019`.

| Metric | Value |
|---|---|
| Rows loaded | 42,672,743 (7.45 GB CSV, ~10.5 min on a laptop in Docker) |
| Usable rows | 42,672,441 (99.9993%) |
| Bays (street markers) / sensor devices | 5,013 / 6,665 |
| Street blocks | 339 |
| Time range (Melbourne) | 1 Jan 2019 00:00 → 31 Dec 2019 23:59:54 |

## Linking 2019 history to today's bays (silver layer)

There is no bay ID shared between the 2019 history and today's live feed (the `marker_id` link in the City's
documentation no longer exists). Both describe *where* a bay is, though, so they are joined at the **street-block**
level: 2019's `StreetName` + two cross streets ↔ today's `RoadSegmentDescription` ↔ live `KerbsideID`.

| Metric | Value |
|---|---|
| 2019 blocks | 337 (from 343 spellings) |
| Matched exactly | 84.3% of 2019 rows |
| Matched by chaining split segments | 3.1% |
| **Total 2019 rows linked to today's map** | **87.4%** |
| Live bays with a block (and so with history) | 2,482 of 6,324, across 154 blocks |

**How matching works.** Street names are normalised (case, punctuation, `St`→`Street`, `Lt`→`Little`, but
`St Kilda Road` keeps its Saint). Today's map is finer than 2019's: blocks are split at laneways (e.g. City Road
Kings Way–Power St is now two segments joined at Balston St). So each 2019 block is matched to the chain of segments
along the same street between its two cross streets.

**What I got wrong first, and fixed.** My first version also matched blocks that shared just one cross street
with a segment. Checking real cases (La Trobe St, William–Queen) showed this could pick the *neighbouring* block
when the right segment was missing. A wrong match silently corrupts training data, so v2 never guesses: blocks
without a provable chain stay unmatched. The match rate fell from 89.4% to 87.4%, and every match is now justified.

**Unmatched blocks** (12.6% of rows) are mostly blocks that no longer appear in today's bays dataset, e.g. William
St (Little Bourke–Bourke) and much of Docklands, which suggests their parking has been removed since 2019. They're
still used for **training**; forecasts are only **served** for blocks linked to today's bays.
Known issue: 12 segments fall within two 2019 blocks (the first is kept).

**What I found while building it**
- **Rows are status intervals, not parking sessions.** Each row says a bay was occupied *or* vacant from A to B, so occupancy at any moment = the number of occupied intervals covering it.
- **Timestamps are Melbourne local time with no offset.** They're converted to UTC, with the two DST nights flagged (10,504 rows). The data spans exactly one Melbourne calendar year, which confirms that reading.
- **Sensors get replaced.** There are 6,665 device IDs for 5,013 bays, so the bay key is `street_marker`, not `device_id`.
- **`DurationMinutes` is unreliable text** (e.g. `"2,880"`). Duration is recomputed from the timestamps; 9,249 rows disagree with the file's value by more than a minute.
- **Quality flags, not deletes.** 217 negative intervals, 85 over 24 h, 21,046 zero-length. Every row is kept, with flags and an `is_usable` column.
- **No bay-level ID links 2019 to today's live feed.** The two are joined at the **road-segment (city block)** level instead, which is also what drivers care about. This is why the model forecasts free bays per block.
- **The City's system splits intervals at restriction boundaries.** 518,800 intervals run exactly 00:00 → 07:30
  (Melbourne time). That's 1.2% of rows, and it explains the 7.5 h spike in the duration distribution. Negative
  intervals cluster at the same boundaries (07:30, 18:30, 00:00). Splits don't affect **occupancy** (a car is
  counted the same either way), but they would make **stay lengths** look shorter, so session statistics need the
  split intervals stitched back together first.
- **The October DST night causes negative durations.** 51 of the 217 negative intervals fall on 6 Oct 2019, when
  2:00–2:59 am doesn't exist but the source system still recorded times in it.
- **Overnight activity is real.** Even at 1–4 am, around 600 intervals start per hour, so the model covers all 24
  hours rather than only restriction hours.

## Occupancy per block (gold layer)

`spark/jobs/gold_build.py` spreads every interval across the 15-minute slots it overlaps and computes, per block and
slot, the **time-weighted** number of bays reporting, occupied and free. A car parked for 5 minutes counts as a
third of a bay for that slot; offline sensors don't count as reporting. Overlapping records from sensor swaps
(278k bay-slots) are capped so a bay never counts twice.

| Metric | Value |
|---|---|
| Rows | 10.6M (337 blocks × 15-min slots across 2019, ~90% of the full grid) |
| Mean occupancy | 48% |
| Block-slots with < 1 free bay | 14% |
| Bays reporting per block (p10 / median / p90) | 2 / 9 / 31 |

![Average occupancy by hour, weekday vs weekend, 2019](docs/images/hourly_occupancy_2019.png)

- **Weekdays peak at midday** (68% at 12:00), then **dip in the late afternoon** (48% at 17:00).
- **A second peak follows 18:30**, when most meters switch off (63–66% at 19:00–20:00). Weekend evenings are the
  busiest time of the week.
- **Known limitation:** clearway bays (no stopping in peak hours) still report as vacant, so part of the afternoon
  dip may be bays that look free but can't legally be used. The `sign` column could separate these.

## Forecasting free bays

`spark/jobs/model_train.py` forecasts free bays per block 15, 30 and 60 minutes ahead with Spark MLlib
gradient-boosted trees.

**Honest evaluation.** Train on Jan–Sep 2019, choose between model variants on October, then report Nov–Dec once.
Profiles and averages are learned from training months only. Features are joined on exact (block, time), so a
sensor outage leaves a gap rather than silently using the wrong time.

**Baselines first.** A forecast is only useful if it beats: *same as now* (persistence), *same time last week*,
and *this block's usual occupancy for the hour*.

| Horizon | Model MAE (bays) | Same as now | Last week | Usual for hour | vs best baseline |
|---|---|---|---|---|---|
| 15 min | **0.575** | 0.582 | 2.062 | 1.885 | +1.2% |
| 30 min | **0.862** | 0.902 | 2.063 | 1.889 | +4.4% |
| 60 min | **1.179** | 1.349 | 2.063 | 1.896 | **+12.6%** (RMSE −22%) |

**What I got wrong first.** My first model predicted free bays directly and *lost* to "same as now" at 15 and 30
minutes. It leaned on the current value for ~75% of its decisions, and tree ensembles approximate "copy this number"
as a staircase, so small errors added up across blocks of 2 to 100+ bays. Reframing the target as the **change in
occupancy rate** (weighted by block size) let "no change" be the easy default. The reframed model is 9–19% better and
beats every baseline. An absolute-loss version was also tried and rejected on validation: Spark's absolute-loss GBT
overshoots when the target is a small rate change.

**What it learned.** The top features are the block's usual hourly pattern, current occupancy, last week, time of day
and **minutes from 18:30**, the meter cut-off behind the evening surge in the chart above.

**Limitations.** At 15 minutes the model essentially ties persistence: parking rarely changes that fast. For the yes/no
question "will this block be full?", persistence is still better at 15–30 minutes (F1 0.82 vs 0.75); a dedicated
classifier is future work. Trained on pre-COVID 2019 data, so live accuracy needs checking against today's patterns.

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
