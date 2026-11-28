"""Look at today's road segments for a few ambiguous 2019 blocks, and at unparseable descriptions."""
import pandas as pd

from parking_pulse.blocks import parse_description

bays = pd.read_csv("data/raw/on-street-parking-bays.csv", dtype=str, keep_default_na=False)
segs = bays.groupby("RoadSegmentID")["RoadSegmentDescription"].first()

for street in ["La Trobe Street", "William Street", "City Road"]:
    print(f"\n=== Today's segments on {street} ===")
    hits = segs[segs.str.lower().str.startswith(street.lower() + " between")]
    print(hits.sort_values().to_string())

bad = segs[segs.map(parse_description).isna()]
print(f"\n=== {len(bad)} descriptions that don't parse (first 25) ===")
print(bad.head(25).to_string())