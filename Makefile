.PHONY: install up down logs test lint poll-once backfill silver gold model

install:            ## local dev environment
	python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .

up:                 ## start the full stack (Kafka, poller, Spark, dashboard)
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f poller bronze-stream

test:
	python -m pytest -v

lint:
	ruff check .

poll-once:          ## hit the live API once and print events (no Kafka needed)
	python -m parking_pulse.ingest.poller --once --dry-run | head -20

backfill:           ## load the 2019 history (needs data/raw/On-street_Car_Parking_Sensor_Data_-_2019.csv)
	docker compose run --rm --service-ports backfill-2019

silver:             ## road-segment matching + silver intervals (run after backfill)
	docker compose build && docker compose run --rm --service-ports silver-build

gold:               ## occupancy per block per 15 min (run after silver)
	docker compose build && docker compose run --rm --service-ports gold-build

model:              ## train + evaluate free-bay forecasts (run after gold)
	docker compose build && docker compose run --rm --service-ports model-train
