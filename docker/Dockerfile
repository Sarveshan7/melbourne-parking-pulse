# One image for the poller, Spark jobs and dashboard: keeps the stack simple.
FROM python:3.12-slim

# Spark needs a JVM (Spark 4.x supports Java 17 and 21).
RUN apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

COPY spark ./spark
COPY dashboard ./dashboard

ENV PYTHONUNBUFFERED=1
