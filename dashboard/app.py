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
# A bay whose status hasn't changed for this long is treated as a faulty or
# removed sensor. On 27 Nov 2026, 22% of bays had not changed in 11+ months.
STALE_AFTER = pd.Timedelta(hours=int(os.getenv("STALE_AFTER_HOURS", "168")))  # 7 days

COLOURS = {"vacant": "#1BAF7A", "occupied": "#D64545", "stale": "#9AA0A6"}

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


def flag_stale(status: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add event_ts as UTC, the time since the last change, and an is_stale flag."""
    event_ts = pd.to_datetime(status["event_ts"])
    if event_ts.dt.tz is None:  # Spark writes UTC instants; make that explicit
        event_ts = event_ts.dt.tz_localize("UTC")
    age = now - event_ts
    return status.assign(event_ts=event_ts, age=age, is_stale=age > STALE_AFTER)


st.title("Melbourne Parking Pulse")
st.caption(
    "Live on-street parking from City of Melbourne in-ground sensors. "
    f"Refreshes every {REFRESH_SECONDS}s."
)

@st.fragment(run_every=REFRESH_SECONDS)
def live_view() -> None:
    """Re-runs every REFRESH_SECONDS so the page updates without a browser refresh."""
    status = load_latest_status()
    if status.empty:
        st.info("Waiting for data. Is the poller and bronze stream running? See README > Quickstart.")
        return

    status = flag_stale(status, now=pd.Timestamp.now(tz="UTC"))
    active = status[~status["is_stale"]]
    stale_count = int(status["is_stale"].sum())

    occupied = int((active["status"] == "occupied").sum())
    vacant = int((active["status"] == "vacant").sum())
    newest = status["event_ts"].dt.tz_convert("Australia/Melbourne").max()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active bays", f"{len(active):,}")
    c2.metric("Vacant now", f"{vacant:,}")
    c3.metric("Occupancy", f"{occupied / len(active):.0%}" if len(active) else "n/a")
    c4.metric(
        "Stale sensors",
        f"{stale_count:,}",
        help=f"No status change for more than {STALE_AFTER.days} days. Excluded from the other figures.",
    )
    c5.metric("Latest sensor update", newest.strftime("%H:%M:%S") if pd.notna(newest) else "n/a")

    show_stale = st.toggle("Show stale sensors on the map (grey)", value=False)
    map_df = status if show_stale else active
    map_df = map_df.assign(
        color=map_df["status"].where(~map_df["is_stale"], "stale").map(COLOURS)
    )
    st.map(map_df, latitude="lat", longitude="lon", color="color", size=6)

    st.caption(f"Last refreshed {pd.Timestamp.now(tz='Australia/Melbourne'):%H:%M:%S} (Melbourne time)")


live_view()

st.caption(
    "🟢 vacant · 🔴 occupied · ⚪ stale (no change in "
    f"{STALE_AFTER.days}+ days). Data: City of Melbourne Open Data, "
    "On-street Parking Bay Sensors (CC BY 4.0). Sensor data can be delayed during relay network outages."
)
