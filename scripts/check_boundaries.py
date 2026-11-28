"""Do intervals start/end exactly on restriction boundaries (e.g. 07:30:00 local)?"""
import pandas as pd

LAKE = "data/lake/bronze/sensor_history_2019"
cols = ["arrival_ts", "departure_ts", "duration_s", "flag_end_before_start"]


def local_hhmmss(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_localize("UTC").dt.tz_convert("Australia/Melbourne").dt.strftime("%H:%M:%S")


# 1) The 217 negative intervals: what local times do they start/end at?
neg = pd.read_parquet(LAKE, columns=cols, filters=[("flag_end_before_start", "==", True)])
print("Negative intervals:", len(neg))
print("Most common local DEPARTURE times:\n", local_hhmmss(neg.departure_ts).value_counts().head(5))
print("Most common local ARRIVAL times:\n", local_hhmmss(neg.arrival_ts).value_counts().head(5))

# 2) The p99 spike: how many intervals last exactly 7.5 h, and when do they start/end?
spike = pd.read_parquet(LAKE, columns=cols, filters=[("duration_s", "==", 27000)])
print("\nIntervals of exactly 27,000 s (7.5 h):", f"{len(spike):,}")
print("Most common local start -> end:")
print((local_hhmmss(spike.arrival_ts) + " -> " + local_hhmmss(spike.departure_ts)).value_counts().head(5))