"""Quick profile of a large CSV before building a pipeline on it.

Reads only the first N rows (default 100,000), so it's fast even on multi-GB files.

Usage:
    python scripts/explore_csv.py data/raw/on-street-car-parking-sensor-data-2019.csv
    python scripts/explore_csv.py data/raw/on-street-parking-bays.csv --rows 50000
    python scripts/explore_csv.py data/raw/big.csv --count-rows   # also count every row (slow)

Writes the same report to data/profiles/<file name>.txt so you can keep notes beside it.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 40)


def count_rows(path: Path) -> int:
    """Count data rows without loading the file into memory."""
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1  # minus the header


def profile(path: Path, rows: int) -> None:
    df = pd.read_csv(path, nrows=rows, low_memory=False)

    print(f"FILE: {path.name}  ({path.stat().st_size / 1e9:.2f} GB on disk)")
    print(f"Profiled the first {len(df):,} rows, {df.shape[1]} columns\n")

    print("=== FIRST 5 ROWS ===")
    print(df.head().to_string(), "\n")

    print("=== COLUMNS ===")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "nulls": df.isna().sum(),
            "null_%": (df.isna().mean() * 100).round(1),
            "unique": df.nunique(),
            "example": df.apply(lambda c: c.dropna().iloc[0] if c.notna().any() else None),
        }
    )
    print(summary.to_string(), "\n")

    # Columns that look like IDs: names hinting at an id/marker/device, or nearly unique values.
    id_like = [
        c for c in df.columns
        if any(k in c.lower() for k in ("id", "marker", "device", "kerbside", "bay"))
    ]
    print("=== ID-LIKE COLUMNS (candidates for joining to the live feed's kerbsideid) ===")
    for c in id_like:
        sample = df[c].dropna().astype(str).unique()[:8]
        print(f"  {c:<25} unique={df[c].nunique():>8,}  sample={list(sample)}")
    print()

    # Columns that look like timestamps: try to parse a sample, show the raw format.
    print("=== TIMESTAMP-LIKE COLUMNS ===")
    for c in df.columns:
        if not pd.api.types.is_string_dtype(df[c]):  # 'object' in pandas 2, 'str' in pandas 3
            continue
        sample = df[c].dropna().head(200)
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() > 0.9:
            full = pd.to_datetime(df[c], errors="coerce", format="mixed")
            print(
                f"  {c:<25} raw example={sample.iloc[0]!r:<32} "
                f"range={full.min()} -> {full.max()}  unparseable={full.isna().sum():,}"
            )
    print()

    print("=== NUMERIC SUMMARY ===")
    numeric = df.select_dtypes("number")
    if not numeric.empty:
        print(numeric.describe().T.round(2).to_string())
    print()

    print("=== LOW-CARDINALITY COLUMNS (value counts) ===")
    for c in df.columns:
        if 1 < df[c].nunique() <= 12:
            counts = df[c].value_counts(dropna=False).head(12).to_dict()
            print(f"  {c}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--rows", type=int, default=100_000, help="rows to profile (default 100,000)")
    parser.add_argument("--count-rows", action="store_true", help="also count all rows in the file (slow)")
    args = parser.parse_args()

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        profile(args.csv, args.rows)
        if args.count_rows:
            print(f"\nTOTAL DATA ROWS IN FILE: {count_rows(args.csv):,}")
    report = buffer.getvalue()
    print(report)

    out = Path("data/profiles") / f"{args.csv.stem}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"(report saved to {out})")


if __name__ == "__main__":
    main()
