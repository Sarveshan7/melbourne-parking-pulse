"""Feature alignment, gap handling, leakage safety and metrics for the forecasting job."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pyspark")
from model_train import (  # noqa: E402
    FEATURES,
    add_calendar,
    build_base,
    build_examples,
    build_profiles,
    evaluate,
    predict,
    train_model,
)

pytestmark = pytest.mark.spark
MEL = ZoneInfo("Australia/Melbourne")


def epoch(y, mo, d, h, mi):
    return int(datetime(y, mo, d, h, mi, tzinfo=MEL).timestamp())


@pytest.fixture
def melbourne(spark):
    original = spark.conf.get("spark.sql.session.timeZone")
    spark.conf.set("spark.sql.session.timeZone", "Australia/Melbourne")
    yield spark
    spark.conf.set("spark.sql.session.timeZone", original)


def occupancy(spark, rows):
    """rows: (block_id, epoch_s, free_bays, bays_reporting)."""
    data = [(b, s, float(f), float(r), 1 - f / r) for b, s, f, r in rows]
    schema = "block_id string, slot_s long, free_bays double, bays_reporting double, occupancy_rate double"
    return spark.createDataFrame(data, schema)


def test_calendar_is_melbourne_local(melbourne):
    df = melbourne.createDataFrame([(epoch(2019, 11, 5, 18, 45),)], "t long")  # Melbourne Cup, a Tuesday
    row = add_calendar(df, "t").first()
    assert (row.hour, row.minute_of_day, row.dow, row.is_weekend, row.is_holiday) == (18, 1125, 3, 0, 1)
    assert row.minutes_from_1830 == 15


def test_targets_and_lags_line_up_and_gaps_stay_missing(melbourne):
    t = epoch(2019, 3, 4, 10, 0)
    rows = [
        ("B", t - 3600, 6, 10), ("B", t - 1800, 5, 10), ("B", t - 900, 4, 10),  # history
        ("B", t, 3, 10),                                                        # now
        ("B", t + 900, 2, 10),                                                  # target for h=15
        # t + 1800 missing (sensor outage) -> no h=30 example for t
        ("B", t + 3600 - 7 * 86400, 7, 10),                                     # last week, for h=60
        ("B", t + 3600, 1, 10),                                                 # target for h=60
    ]
    occ = occupancy(melbourne, rows)
    base = build_base(occ)
    profiles = build_profiles(occ, split_s=epoch(2019, 11, 1, 0, 0))

    def example(h):
        ex = build_examples(base, occ, profiles, h, global_rate=0.5).filter(f"slot_s = {t}").collect()
        return ex[0] if ex else None

    e15 = example(15)
    assert (e15.free_now, e15.target_free, e15.free_lag15, e15.free_lag30, e15.free_lag60) == (3, 2, 4, 5, 6)
    assert e15.delta_15 == -1
    assert e15.hour == 10  # calendar of the target time (10:15)

    assert example(30) is None  # missing target slot: no example, rather than a wrong one

    e60 = example(60)
    assert (e60.target_free, e60.free_last_week, e60.hour) == (1, 7, 11)


def test_missing_lags_and_last_week_are_filled_from_next_best(melbourne):
    t = epoch(2019, 3, 4, 10, 0)
    occ = occupancy(melbourne, [("B", t, 3, 10), ("B", t + 900, 2, 10)])
    ex = build_examples(build_base(occ), occ, build_profiles(occ, epoch(2019, 11, 1, 0, 0)), 15, 0.5).first()
    assert (ex.free_lag15, ex.free_lag30, ex.free_lag60) == (3, 3, 3)  # no history: fall back to now
    assert ex.free_last_week == pytest.approx(ex.profile_free)
    assert all(ex[f] is not None for f in FEATURES)


def test_profiles_use_training_months_only(melbourne):
    split = epoch(2019, 11, 1, 0, 0)
    rows = [
        ("B", epoch(2019, 3, 4, 10, 0), 5, 10),   # train: 50% occupied at 10:00 on a weekday
        ("B", epoch(2019, 11, 4, 10, 0), 0, 10),  # test: 100% occupied; must NOT leak into the profile
    ]
    by_hour, by_block = build_profiles(occupancy(melbourne, rows), split)
    assert [r.profile_rate for r in by_hour.collect()] == [0.5]
    assert [r.block_rate for r in by_block.collect()] == [0.5]


def test_evaluate(spark):
    rows = [(3.0, 3.0, 0.5, 12), (0.0, 1.0, 0.0, 12), (2.0, 0.0, 2.0, 3)]
    df = spark.createDataFrame(rows, "target_free double, a double, b double, hour int")
    m = evaluate(df, {"a": "a", "b": "b"})
    assert m["n_test"] == 3
    assert m["a"]["mae"] == pytest.approx((0 + 1 + 2) / 3, abs=1e-3)
    assert m["a"]["mae_10_20h"] == pytest.approx(0.5, abs=1e-3)  # only the two 12:00 rows
    # full = target < 1: only row 2. 'a' predicts full on row 3 (wrong) and misses row 2.
    assert (m["a"]["full_precision"], m["a"]["full_recall"]) == (0.0, 0.0)
    # 'b' predicts full on rows 1 and 2: one right, one wrong.
    assert (m["b"]["full_precision"], m["b"]["full_recall"]) == (0.5, 1.0)


def test_train_and_predict_smoke(melbourne):
    start = epoch(2019, 3, 4, 0, 0)
    rows = []
    for i in range(400):  # four days of a block whose free bays follow the time of day
        hour = (i // 4) % 24
        free = 8 if hour < 8 else 2
        rows.append(("B", start + i * 900, free, 10))
    occ = occupancy(melbourne, rows)
    ex = build_examples(build_base(occ), occ, build_profiles(occ, epoch(2019, 11, 1, 0, 0)), 15, 0.5)
    for mode in ("level", "delta_rate"):
        assembler, model = train_model(ex, mode)
        out = predict(assembler, model, ex, mode).select("pred_model", "reporting_now").collect()
        assert len(out) > 300
        assert all(0 <= r.pred_model <= r.reporting_now for r in out)  # clipped to a valid range


def test_delta_rate_prediction_converts_back_to_bays(spark):
    class Fixed:
        """Stands in for a fitted model that always predicts a -0.2 change in occupancy rate."""
        def transform(self, df):
            from pyspark.sql import functions as F
            return df.withColumn("raw_pred", F.lit(-0.2))

    class NoAssembler:
        def transform(self, df):
            return df.withColumn("features", df["free_now"])

    df = spark.createDataFrame([(3.0, 10.0), (1.0, 10.0)], "free_now double, reporting_now double")
    out = [r.pred_model for r in predict(NoAssembler(), Fixed(), df, "delta_rate").collect()]
    # 3 free - 0.2 x 10 bays = 1 free; 1 free - 2 = -1, clipped to 0.
    assert out == [pytest.approx(1.0), 0.0]
