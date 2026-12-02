"""Train and evaluate free-bay forecasts per street block, 15 / 30 / 60 minutes ahead.

Question: "it's time t; how many bays will be free on this block at t + h?"

Honest evaluation, unlike a random split:
  * Time-based split: train on Jan-Sep 2019, choose between model variants on October
    (validation), then report Nov-Dec (test) once. The model never sees later months,
    including through its features, and the test set is never used to make choices.
  * Baselines first: a model is only useful if it beats
      persistence   "it'll be the same as now"
      last week     "same block, same time last week"
      profile       "this block's usual occupancy at this hour" (learned from training months only)
  * Metrics a driver understands: MAE in bays, and how well we predict a *full* block (< 1 free bay).

Features are built with joins on (block, slot) rather than window lag(), so a missing slot
(sensor outage) gives a missing feature instead of silently using the wrong time.

Two model variants are compared on validation:
  level       predict free bays directly (v1). Lost to persistence at 15-30 min: trees approximate
              "output = free_now" as a staircase, and squared loss / big blocks dominate training.
  delta_rate  predict the CHANGE in occupancy rate from now, then convert back to bays (v2). Doing
              nothing is just "predict 0", easy for trees; rates make 2-bay and 100-bay blocks
              comparable; weighting by block size makes errors count in bays.
              Squared loss, not absolute: Spark's absolute-loss GBT fits the *sign* of each error
              (+-1) with steps of up to stepSize, which overshoots badly when the target is a
              rate change of about +-0.05 (checked on validation: worse than persistence).

Inputs   gold/block_occupancy_15min
Outputs  models/gbt_free_bays_h{15,30,60}, gold/test_predictions, _reports/model_metrics.json

Run (inside Docker, from the repo root):
    docker compose run --rm --service-ports model-train
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pyspark import StorageLevel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

LAKE = os.getenv("LAKE_PATH", "/data/lake")
GOLD = f"{LAKE}/gold"
MODELS = f"{LAKE}/models"
REPORTS = Path(f"{LAKE}/_reports")

LOCAL_TZ = "Australia/Melbourne"
SLOT_S = 15 * 60
WEEK_S = 7 * 24 * 3600
HORIZONS_MIN = [int(h) for h in os.getenv("HORIZONS_MIN", "15,30,60").split(",")]
VALIDATION_LOCAL = datetime(2019, 10, 1, tzinfo=ZoneInfo(LOCAL_TZ))  # validation = October 2019
SPLIT_LOCAL = datetime(2019, 11, 1, tzinfo=ZoneInfo(LOCAL_TZ))  # test = targets from 1 Nov 2019
TARGET_MODES = ("level", "delta_rate")
TRAIN_SAMPLE = float(os.getenv("TRAIN_SAMPLE", "0.15"))  # GBT on a laptop: train on a random 15%
GBT_PARAMS = {"maxDepth": 6, "maxIter": int(os.getenv("GBT_ITERS", "50")), "stepSize": 0.1,
              "subsamplingRate": 0.8, "seed": 42}
METERS_OFF_MINUTE = 18 * 60 + 30  # 18:30, when most meters stop: the evening surge in the gold chart

# Victorian public holidays, 2019 (Business Victoria).
VIC_HOLIDAYS_2019 = [
    "2019-01-01", "2019-01-28", "2019-03-11", "2019-04-19", "2019-04-20", "2019-04-21", "2019-04-22",
    "2019-04-25", "2019-06-10", "2019-09-27", "2019-11-05", "2019-12-25", "2019-12-26",
]

FEATURES = [
    "free_now", "reporting_now", "rate_now",
    "free_lag15", "free_lag30", "free_lag60", "delta_15",
    "free_last_week", "profile_rate", "profile_free", "block_rate",
    "hour", "minute_of_day", "dow", "is_weekend", "is_holiday", "minutes_from_1830",
]


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("parking-pulse-model")
        .config("spark.sql.session.timeZone", LOCAL_TZ)  # calendar features are Melbourne local time
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "128"))
        .getOrCreate()
    )


def keyed(occupancy: DataFrame) -> DataFrame:
    """(block_id, slot_s) keyed occupancy, with slot_s as epoch seconds."""
    return occupancy.select(
        "block_id",
        F.unix_timestamp("slot_start").alias("slot_s"),
        "free_bays",
        "bays_reporting",
        "occupancy_rate",
    )


def shifted(occ: DataFrame, value: str, offset_s: int, name: str) -> DataFrame:
    """occ's `value` re-keyed so that it lines up with the slot `offset_s` seconds later.

    shifted(occ, "free_bays", 900, "free_lag15") joined on (block_id, slot_s) gives,
    for each slot t, the free bays at t - 15 min.
    """
    return occ.select("block_id", (F.col("slot_s") + offset_s).alias("slot_s"), F.col(value).alias(name))


def add_calendar(df: DataFrame, ts_s: str) -> DataFrame:
    """Calendar features of the *target* time (epoch seconds in column ts_s), in Melbourne time."""
    ts = F.timestamp_seconds(F.col(ts_s))
    minute_of_day = F.hour(ts) * 60 + F.minute(ts)
    return (
        df.withColumn("hour", F.hour(ts))
        .withColumn("minute_of_day", minute_of_day)
        .withColumn("dow", F.dayofweek(ts))  # 1 = Sunday
        .withColumn("is_weekend", F.dayofweek(ts).isin(1, 7).cast("int"))
        .withColumn("is_holiday", F.date_format(ts, "yyyy-MM-dd").isin(VIC_HOLIDAYS_2019).cast("int"))
        .withColumn("day_type", F.when(F.col("is_weekend") == 1, "weekend").otherwise("weekday"))
        .withColumn("minutes_from_1830", minute_of_day - METERS_OFF_MINUTE)
    )


def build_base(occ: DataFrame) -> DataFrame:
    """Everything known at time t that doesn't depend on the horizon: now + recent history."""
    now = occ.select(
        "block_id", "slot_s",
        F.col("free_bays").alias("free_now"),
        F.col("bays_reporting").alias("reporting_now"),
        F.col("occupancy_rate").alias("rate_now"),
    )
    for minutes in (15, 30, 60):
        lag = shifted(occ, "free_bays", minutes * 60, f"free_lag{minutes}")
        now = now.join(lag, ["block_id", "slot_s"], "left")
    return now


def build_profiles(occ: DataFrame, split_s: int) -> tuple[DataFrame, DataFrame]:
    """Each block's usual occupancy by hour and day type, from TRAINING months only (no leakage)."""
    train = add_calendar(occ.filter(F.col("slot_s") < split_s), "slot_s")
    by_hour = train.groupBy("block_id", "day_type", "hour").agg(F.avg("occupancy_rate").alias("profile_rate"))
    by_block = train.groupBy("block_id").agg(F.avg("occupancy_rate").alias("block_rate"))
    return by_hour, by_block


def build_examples(base: DataFrame, occ: DataFrame, profiles: tuple[DataFrame, DataFrame], horizon_min: int,
                   global_rate: float) -> DataFrame:
    """One row per (block, t) with features known at t and the target: free bays at t + h."""
    h = horizon_min * 60
    target = shifted(occ, "free_bays", -h, "target_free")  # value at t + h, keyed to t
    last_week = shifted(occ, "free_bays", WEEK_S - h, "free_last_week")  # value at t + h - 7 days
    by_hour, by_block = profiles

    df = (
        base.join(target, ["block_id", "slot_s"], "inner")
        .join(last_week, ["block_id", "slot_s"], "left")
        .withColumn("target_s", F.col("slot_s") + h)
    )
    df = add_calendar(df, "target_s")
    df = df.join(by_hour, ["block_id", "day_type", "hour"], "left").join(by_block, ["block_id"], "left")

    # Fill gaps from the next-best information instead of dropping rows.
    block_rate = F.coalesce(F.col("block_rate"), F.lit(global_rate))
    profile_rate = F.coalesce(F.col("profile_rate"), block_rate)
    profile_free = F.col("reporting_now") * (1 - profile_rate)
    return (
        df.withColumn("block_rate", block_rate)
        .withColumn("profile_rate", profile_rate)
        .withColumn("profile_free", profile_free)
        .withColumn("free_lag15", F.coalesce("free_lag15", "free_now"))
        .withColumn("free_lag30", F.coalesce("free_lag30", "free_lag15"))
        .withColumn("free_lag60", F.coalesce("free_lag60", "free_lag30"))
        .withColumn("delta_15", F.col("free_now") - F.col("free_lag15"))
        .withColumn("free_last_week", F.coalesce("free_last_week", "profile_free"))
        .withColumn("horizon_min", F.lit(horizon_min))
    )


def evaluate(pred: DataFrame, methods: dict[str, str]) -> dict:
    """MAE/RMSE in bays, busy-hour MAE, and full-block (< 1 free bay) precision/recall per method."""
    actual = F.col("target_free")
    actual_full = actual < 1
    busy = F.col("hour").between(10, 20)
    aggs = [F.count(F.lit(1)).alias("n")]
    for name, col in methods.items():
        err = F.col(col) - actual
        predicted_full = F.col(col) < 1
        aggs += [
            F.avg(F.abs(err)).alias(f"{name}__mae"),
            F.sqrt(F.avg(err * err)).alias(f"{name}__rmse"),
            F.avg(F.when(busy, F.abs(err))).alias(f"{name}__mae_10_20h"),
            F.sum((predicted_full & actual_full).cast("int")).alias(f"{name}__tp"),
            F.sum((predicted_full & ~actual_full).cast("int")).alias(f"{name}__fp"),
            F.sum((~predicted_full & actual_full).cast("int")).alias(f"{name}__fn"),
        ]
    row = pred.agg(*aggs).first().asDict()

    result = {"n_test": row["n"]}
    for name in methods:
        tp, fp, fn = (row[f"{name}__{k}"] or 0 for k in ("tp", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[name] = {
            "mae": round(row[f"{name}__mae"], 3),
            "rmse": round(row[f"{name}__rmse"], 3),
            "mae_10_20h": round(row[f"{name}__mae_10_20h"] or 0.0, 3),
            "full_precision": round(precision, 3),
            "full_recall": round(recall, 3),
            "full_f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        }
    return result


def train_model(train: DataFrame, mode: str):
    """level: label = free bays at t+h (v1).
    delta_rate: label = change in occupancy rate, (target_free - free_now) / reporting_now,
    weighted by reporting_now so each bay's error counts equally (v2). Both use squared loss."""
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    if mode == "level":
        data = train.withColumn("label", F.col("target_free"))
        gbt = GBTRegressor(labelCol="label", predictionCol="raw_pred", **GBT_PARAMS)
    elif mode == "delta_rate":
        data = train.filter(F.col("reporting_now") >= 1).withColumn(
            "label", (F.col("target_free") - F.col("free_now")) / F.col("reporting_now")
        )
        gbt = GBTRegressor(
            labelCol="label", predictionCol="raw_pred", weightCol="reporting_now", **GBT_PARAMS
        )
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return assembler, gbt.setFeaturesCol("features").fit(assembler.transform(data))


def predict(assembler, model, df: DataFrame, mode: str) -> DataFrame:
    raw = F.col("raw_pred")
    free = raw if mode == "level" else F.col("free_now") + raw * F.col("reporting_now")
    # Free bays can't be negative or exceed the bays reporting.
    clipped = F.least(F.greatest(free, F.lit(0.0)), F.col("reporting_now"))
    return model.transform(assembler.transform(df)).withColumn("pred_model", clipped).drop("features")


def main() -> None:
    started = time.time()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")
    val_s, test_s = int(VALIDATION_LOCAL.timestamp()), int(SPLIT_LOCAL.timestamp())

    occ = keyed(spark.read.parquet(f"{GOLD}/block_occupancy_15min")).persist(StorageLevel.MEMORY_AND_DISK)
    # Everything learned from data (profiles, global rate, models) uses training months only.
    global_rate = occ.filter(F.col("slot_s") < val_s).agg(F.avg("occupancy_rate")).first()[0]
    profiles = build_profiles(occ, val_s)
    base = build_base(occ).persist(StorageLevel.DISK_ONLY)

    baselines = {"persistence": "free_now", "last_week": "free_last_week", "profile": "profile_free"}
    report = {
        "split": {"train": f"targets before {VALIDATION_LOCAL.date()}",
                  "validation": f"{VALIDATION_LOCAL.date()} to {SPLIT_LOCAL.date()}",
                  "test": f"{SPLIT_LOCAL.date()} to end of 2019"},
        "train_sample": TRAIN_SAMPLE, "gbt_params": GBT_PARAMS, "features": FEATURES, "horizons": {},
    }

    for horizon in HORIZONS_MIN:
        t0 = time.time()
        examples = build_examples(base, occ, profiles, horizon, global_rate)
        train = examples.filter(F.col("target_s") < val_s).sample(fraction=TRAIN_SAMPLE, seed=42).persist(
            StorageLevel.DISK_ONLY
        )
        val = examples.filter((F.col("target_s") >= val_s) & (F.col("target_s") < test_s))
        test = examples.filter(F.col("target_s") >= test_s)

        # 1) Choose the variant on validation (October) only.
        fitted, validation = {}, {}
        for mode in TARGET_MODES:
            print(f"\n[h={horizon} min] training '{mode}' on a {TRAIN_SAMPLE:.0%} sample of Jan-Sep...")
            fitted[mode] = train_model(train, mode)
            validation[mode] = evaluate(predict(*fitted[mode], val, mode), {"model": "pred_model"})["model"]
        validation["persistence"] = evaluate(val, {"persistence": "free_now"})["persistence"]
        chosen = min(TARGET_MODES, key=lambda m: validation[m]["mae"])
        print(f"[h={horizon} min] validation MAE: "
              + ", ".join(f"{k} {v['mae']}" for k, v in validation.items()) + f" -> chose '{chosen}'")

        # 2) Report the chosen variant on the test months, once.
        assembler, model = fitted[chosen]
        model.write().overwrite().save(f"{MODELS}/gbt_free_bays_h{horizon}")
        scored = predict(assembler, model, test, chosen).persist(StorageLevel.DISK_ONLY)
        metrics = evaluate(scored, {"model": "pred_model", **baselines})
        best_baseline = min(baselines, key=lambda m: metrics[m]["mae"])
        importances = model.featureImportances.toArray()
        improvement = 1 - metrics["model"]["mae"] / metrics[best_baseline]["mae"]
        top = {FEATURES[i]: round(float(importances[i]), 3) for i in importances.argsort()[::-1][:8]}
        metrics.update({
            "chosen_variant": chosen,
            "validation": validation,
            "best_baseline": best_baseline,
            "mae_improvement_vs_best_baseline": round(improvement, 3),
            "top_features": top,
            "n_train": train.count(),
            "minutes": round((time.time() - t0) / 60, 1),
        })
        report["horizons"][str(horizon)] = metrics

        (
            # horizon_min is encoded in the folder name, so it isn't repeated as a column.
            scored.select("block_id", F.timestamp_seconds("target_s").alias("target_slot"),
                          "target_free", "pred_model", "free_now", "free_last_week", "profile_free",
                          "reporting_now", "hour", "is_weekend")
            .write.mode("overwrite").parquet(f"{GOLD}/test_predictions/horizon_min={horizon}")
        )
        scored.unpersist()
        train.unpersist()
        print(json.dumps(metrics, indent=2))

    report["runtime_min"] = round((time.time() - started) / 60, 1)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== VALIDATION (October 2019, MAE in bays): used to choose the variant ===")
    print("".join(f"{h:>12}" for h in ["horizon", "level (v1)", "delta (v2)", "persist", "chosen"]))
    for h, m in report["horizons"].items():
        v = m["validation"]
        cells = [f"{h} min", v["level"]["mae"], v["delta_rate"]["mae"], v["persistence"]["mae"],
                 m["chosen_variant"]]
        print("".join(f"{c:>12}" for c in cells))

    print("\n=== TEST (Nov-Dec 2019, MAE in bays, reported once) ===")
    header = ["horizon", "model", "persist", "lastweek", "profile", "vs best", "full F1"]
    print("".join(f"{h:>10}" for h in header))
    for h, m in report["horizons"].items():
        cells = [f"{h} min", m["model"]["mae"], m["persistence"]["mae"], m["last_week"]["mae"],
                 m["profile"]["mae"], f"{m['mae_improvement_vs_best_baseline']:.1%}", m["model"]["full_f1"]]
        print("".join(f"{c:>10}" for c in cells))
    print(f"\nFull report: {REPORTS / 'model_metrics.json'}")
    occ.unpersist()
    base.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
