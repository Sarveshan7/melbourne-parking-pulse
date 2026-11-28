"""Edge cases for the 2019 backfill, on a tiny CSV shaped like the real file."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("pyspark")
from backfill_2019 import clean, read_raw  # noqa: E402

pytestmark = pytest.mark.spark

HEADER = (
    "DeviceId,ArrivalTime,DepartureTime,DurationMinutes,StreetMarker,SignPlateID,Sign,AreaName,"
    "StreetId,StreetName,BetweenStreet1ID,BetweenStreet1,BetweenStreet2ID,BetweenStreet2,"
    "SideOfStreet,SideOfStreetCode,SideName,BayId,InViolation,VehiclePresent"
)
TAIL = "Windsor,123,BOURKE STREET,1221,RUSSELL STREET,647,EXHIBITION STREET,3,N,North,1753"

ROWS = {
    # name: (arrival, departure, duration_minutes, sign_plate, sign, violation, present)
    "normal_summer": ("01/15/2019 10:00:00 AM", "01/15/2019 10:06:30 AM", "7", "287", "1P", "False", "True"),
    "end_before_start": ("03/01/2019 09:00:00 AM", "03/01/2019 08:00:00 AM", "0", "", "", "False", "True"),
    "zero_length": ("03/02/2019 09:00:00 AM", "03/02/2019 09:00:00 AM", "0", "", "", "False", "False"),
    "over_24h": ("03/03/2019 09:00:00 AM", "03/05/2019 09:00:00 AM", "2,880", "", "", "True", "True"),
    "mismatch": ("03/04/2019 09:00:00 AM", "03/04/2019 09:10:00 AM", "45", "", "", "False", "True"),
    "dst_ambiguous": ("04/07/2019 02:30:00 AM", "04/07/2019 02:45:00 AM", "15", "", "", "False", "False"),
    "dst_gap": ("10/06/2019 02:30:00 AM", "10/06/2019 03:45:00 AM", "15", "", "", "False", "True"),
    "bad_time": ("garbage", "03/06/2019 09:10:00 AM", "10", "", "", "False", "True"),
    "winter": ("07/01/2019 08:00:00 PM", "07/01/2019 08:30:00 PM", "30", "", "", "FALSE", "true"),
}


@pytest.fixture(scope="module")
def cleaned(spark, tmp_path_factory):
    lines = [HEADER]
    for i, (name, (arr, dep, dur, plate, sign, viol, present)) in enumerate(ROWS.items()):
        dur_field = f'"{dur}"' if "," in dur else dur
        lines.append(f"{9000 + i},{arr},{dep},{dur_field},{name},{plate},{sign},{TAIL},{viol},{present}")
    lines.append("not,enough,columns")  # malformed line
    path = tmp_path_factory.mktemp("raw") / "sample_2019.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    df = clean(read_raw(spark, str(path))).selectExpr(
        "*",
        # Epoch seconds: independent of the session and machine time zone.
        "unix_timestamp(arrival_ts) AS arr_epoch",
        "CAST(arrival_date AS STRING) AS arr_date",
    )
    rows = df.collect()
    by_name = {r.street_marker: r for r in rows if r.street_marker in ROWS}
    malformed = [r for r in rows if r.street_marker not in ROWS]
    return by_name, malformed


def _utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def test_melbourne_local_time_converted_to_utc(cleaned):
    rows, _ = cleaned
    # January is daylight saving (UTC+11): 10:00 local = 23:00 UTC the previous day.
    assert _utc(rows["normal_summer"].arr_epoch) == "2019-01-14 23:00:00"
    # July is standard time (UTC+10): 20:00 local = 10:00 UTC.
    assert _utc(rows["winter"].arr_epoch) == "2019-07-01 10:00:00"
    # The partition date is the Melbourne calendar date, not the UTC one.
    assert rows["normal_summer"].arr_date == "2019-01-15"


def test_normal_row_is_clean_and_typed(cleaned):
    row = cleaned[0]["normal_summer"]
    assert row.duration_s == 390
    assert row.duration_min_reported == 7.0
    assert row.sign_plate_id == 287
    assert row.vehicle_present is True and row.in_violation is False
    assert row.is_usable is True
    assert not any(row[f] for f in row.asDict() if f.startswith("flag_"))


@pytest.mark.parametrize(
    "name, flag, usable",
    [
        ("end_before_start", "flag_end_before_start", False),
        ("zero_length", "flag_zero_length", True),
        ("over_24h", "flag_over_24h", False),
        ("mismatch", "flag_duration_mismatch", True),
        ("dst_ambiguous", "flag_dst_ambiguous", True),
        ("dst_gap", "flag_dst_ambiguous", True),
        ("bad_time", "flag_unparseable_time", False),
    ],
)
def test_quality_flags(cleaned, name, flag, usable):
    row = cleaned[0][name]
    assert row[flag] is True
    assert row.is_usable is usable


def test_comma_in_duration_is_parsed(cleaned):
    row = cleaned[0]["over_24h"]
    assert row.duration_min_reported == 2880.0
    assert row.flag_duration_mismatch is False  # 2 days = 2,880 min, consistent


def test_case_insensitive_booleans(cleaned):
    row = cleaned[0]["winter"]
    assert row.vehicle_present is True and row.in_violation is False


def test_malformed_line_is_kept_and_flagged(cleaned):
    _, malformed = cleaned
    assert len(malformed) == 1
    assert malformed[0].flag_corrupt_row is True
    assert malformed[0].is_usable is False


def test_result_does_not_depend_on_session_time_zone(spark, tmp_path):
    path = tmp_path / "tz.csv"
    path.write_text(
        HEADER + "\n"
        f"1,10/06/2019 02:30:00 AM,10/06/2019 03:45:00 AM,15,tz,,,{TAIL},False,True\n"
        f"2,01/15/2019 10:00:00 AM,01/15/2019 10:06:30 AM,7,tz,,,{TAIL},False,True\n",
        encoding="utf-8",
    )
    original = spark.conf.get("spark.sql.session.timeZone")
    results = []
    try:
        for tz in ("UTC", "Australia/Melbourne", "Asia/Singapore"):
            spark.conf.set("spark.sql.session.timeZone", tz)
            rows = clean(read_raw(spark, str(path))).selectExpr(
                "device_id", "unix_timestamp(arrival_ts) AS epoch", "CAST(arrival_date AS STRING) AS d",
                "duration_s", "flag_dst_ambiguous",
            ).orderBy("device_id").collect()
            results.append([tuple(r) for r in rows])
    finally:
        spark.conf.set("spark.sql.session.timeZone", original)
    assert results[0] == results[1] == results[2]
