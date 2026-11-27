"""Live dashboard (v0): current bay status from the bronze layer.

Later versions read the gold layer (occupancy per street/zone and model
predictions). For now this proves the pipeline works end to end.

Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

LAKE = Path(os.getenv("LAKE_PATH", "data/lake"))
BRONZE = LAKE / "bronze" / "sensor_events"
REFRESH_SECONDS = int(os.getenv("DASHBOARD_REFRESH", "30"))

st.set_page_config(page_title="Melbourne Parking Pulse", page_icon="🅿️", layout="wide")


@st.cache_data(ttl=REFRESH_SECONDS)
def load_latest_status() -> pd.DataFrame:
    """Latest known status per bay, from all bronze files."""
    if not BRONZE.exists() or not any(BRONZE.rglob("*.parquet")):
        return pd.DataFrame()
    df = pd.read_parquet(BRONZE, columns=["kerbside_id", "status", "event_ts", "lat", "lon", "zone_number"])
    return (
        df.sort_values("event_ts")
        .drop_duplicates("kerbside_id", keep="last")
        .dropna(subset=["lat", "lon"])
    )


st.title("Melbourne Parking Pulse")
st.caption(
    "Live on-street parking from City of Melbourne in-ground sensors. "
    f"Refreshes every {REFRESH_SECONDS}s."
)

status = load_latest_status()
if status.empty:
    st.info("Waiting for data. Is the poller and bronze stream running? See README > Quickstart.")
    st.stop()

occupied = int((status["status"] == "occupied").sum())
vacant = int((status["status"] == "vacant").sum())
event_ts = pd.to_datetime(status["event_ts"])
if event_ts.dt.tz is None:  # Spark writes UTC instants; make that explicit
    event_ts = event_ts.dt.tz_localize("UTC")
newest = event_ts.dt.tz_convert("Australia/Melbourne").max()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Bays reporting", f"{len(status):,}")
c2.metric("Vacant now", f"{vacant:,}")
c3.metric("Occupancy", f"{occupied / len(status):.0%}")
c4.metric("Latest sensor update", newest.strftime("%H:%M:%S") if pd.notna(newest) else "n/a")

status = status.assign(
    color=status["status"].map({"vacant": "#1BAF7A", "occupied": "#D64545"})
)
st.map(status, latitude="lat", longitude="lon", color="color", size=6)

st.caption(
    "Data: City of Melbourne Open Data, On-street Parking Bay Sensors (CC BY 4.0). "
    "Sensor data can be delayed during relay network outages."
)
