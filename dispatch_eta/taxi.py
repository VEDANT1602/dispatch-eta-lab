"""Forecast metered duration at pickup on four monthly NYC green taxi files."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "tlc-sources.json"
SOURCE_COLUMNS = ["lpep_pickup_datetime", "lpep_dropoff_datetime", "PULocationID"]
FEATURES = ["zone", "hour", "weekday"]


def source_file(cache, month, digest, prefix, download):
    name = f"green_tripdata_{month}.parquet"
    path = cache / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Pass --download to retrieve the pinned inputs.")
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(prefix + name, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Downloaded source differs from pinned digest: {name}")
        with NamedTemporaryFile(dir=cache, prefix=name, suffix=".part", delete=False) as temp:
            temp.write(content)
        staging = Path(temp.name)
        try:
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Cached source differs from pinned digest: {name}")
    return path


def prepare(frame, month, freeze_at=None):
    start = pd.Timestamp(month + "-01")
    stop = start + pd.offsets.MonthBegin()
    pickup = frame[SOURCE_COLUMNS[0]]
    dropoff = frame[SOURCE_COLUMNS[1]]
    valid_pickup = (pickup >= start) & (pickup < stop)
    positive = dropoff > pickup
    keep = valid_pickup & positive
    immature = keep & (dropoff >= pd.Timestamp(freeze_at)) if freeze_at else pd.Series(False, index=frame.index)
    keep &= ~immature
    zone = frame.loc[keep, "PULocationID"]
    selected = pickup[keep]
    data = pd.DataFrame({
        "zone": zone.where(zone.between(1, 263), 0).fillna(0).astype(int),
        "hour": selected.dt.hour, "weekday": selected.dt.dayofweek,
        "date": selected.dt.strftime("%Y-%m-%d"),
        "minutes": (dropoff[keep] - selected).dt.total_seconds() / 60,
    }).reset_index(drop=True)
    audit = {"source_rows": len(frame), "outside_file_month_or_missing_pickup": int((~valid_pickup).sum()),
             "missing_or_nonpositive_duration": int((valid_pickup & ~positive).sum()),
             "outcome_pending_at_freeze": int(immature.sum()), "included": len(data),
             "included_unknown_pickup_zone": int((data.zone == 0).sum()),
             "included_over_180_minutes": int((data.minutes > 180).sum())}
    return data, audit


def history_median(train, query, min_cell=20):
    """Try successively coarser historical medians where the training cell is sparse."""
    reference = train.assign(weekend=train.weekday >= 5)
    query = query.assign(weekend=query.weekday >= 5)
    estimate = np.full(len(query), np.median(train.minutes))
    for keys in [["zone"], ["zone", "hour"], ["zone", "hour", "weekend"]]:
        table = reference.groupby(keys).minutes.agg(["median", "count"]).reset_index()
        supported = table.loc[table["count"] >= min_cell, keys + ["median"]]
        joined = query[keys].merge(supported, on=keys, how="left", validate="many_to_one", sort=False)
        estimate = np.where(joined["median"].notna(), joined["median"], estimate)
    return estimate


def encoded(frame, zone_encoder):
    hour = 2 * np.pi * frame.hour.to_numpy() / 24
    day = 2 * np.pi * frame.weekday.to_numpy() / 7
    clock = np.column_stack((np.sin(hour), np.cos(hour), np.sin(day), np.cos(day)))
    return hstack((zone_encoder.transform(frame[["zone"]]), csr_matrix(clock)), format="csr")


def promise_buffer(actual, forecast, coverage=0.9):
    """One-sided split-calibration rank among matured, pre-test outcomes."""
    residuals = np.asarray(actual) - np.asarray(forecast)
    rank = math.ceil((len(residuals) + 1) * coverage)
    if not 0 < coverage < 1 or rank > len(residuals) or not np.all(np.isfinite(residuals)):
        raise ValueError("Insufficient finite calibration observations for this coverage.")
    return float(np.partition(residuals, rank - 1)[rank - 1])


def totals(actual, forecast, buffer):
    actual = np.asarray(actual)
    forecast = np.asarray(forecast)
    promise = np.maximum(0, forecast + buffer)
    gap = actual - promise
    return {"count": len(actual), "sum_absolute_error_minutes": float(np.abs(actual - forecast).sum()),
            "covered": int((gap <= 0).sum()), "sum_late_minutes": float(np.maximum(0, gap).sum()),
            "sum_slack_minutes": float(np.maximum(0, -gap).sum())}


def run(cache, out, download=False):
    source = json.loads(SOURCE.read_bytes())
    partitions = {}
    audits = {}
    for month, digest in source["sha256_by_month"].items():
        path = source_file(cache, month, digest, source["url_prefix"], download)
        frame = pq.read_table(path, columns=SOURCE_COLUMNS).to_pandas()
        freeze = {"2024-05": "2024-07-01", "2024-06": "2024-07-01", "2024-07": "2024-08-01"}.get(month)
        partitions[month], audits[month] = prepare(frame, month, freeze)
    train = pd.concat([partitions["2024-05"], partitions["2024-06"]], ignore_index=True)
    calibration, test = partitions["2024-07"], partitions["2024-08"]
    query = pd.concat([calibration[FEATURES], test[FEATURES]], ignore_index=True)
    zone = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(train[["zone"]])
    model = XGBRegressor(objective="reg:absoluteerror", n_estimators=150, max_depth=5, learning_rate=0.08,
                         tree_method="hist", device="cpu", n_jobs=1, random_state=73)
    model.fit(encoded(train[FEATURES], zone), train.minutes)
    forecasts = {"global_median": np.full(len(query), train.minutes.median()),
                 "local_median": history_median(train, query),
                 "xgboost": model.predict(encoded(query, zone)).astype(float)}
    output = {"source_sha256": source["sha256_by_month"], "row_audit": audits, "models": {}}
    records = []
    for name, forecast in forecasts.items():
        cal_pred, test_pred = np.split(forecast, [len(calibration)])
        buffer = promise_buffer(calibration.minutes, cal_pred)
        actual = test.minutes.to_numpy()
        score = totals(actual, test_pred, buffer)
        short = actual <= 180
        output["models"][name] = {"july_buffer_minutes": buffer, **score,
                                  "mae_minutes": score["sum_absolute_error_minutes"] / score["count"],
                                  "upper_promise_coverage": score["covered"] / score["count"],
                                  "up_to_180min_sensitivity": totals(actual[short], test_pred[short], buffer)}
        for date, indices in test.groupby("date").indices.items():
            records.append({"date": date, "model": name, **totals(actual[indices], test_pred[indices], buffer)})
    comparison = pd.DataFrame(records).sort_values(["date", "model"])
    out.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out / "daily.csv", index=False, float_format="%.9f", lineterminator="\n")
    (out / "metrics.json").write_bytes((json.dumps(output, indent=2, allow_nan=False) + "\n").encode())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/tlc-source"))
    parser.add_argument("--out", type=Path, default=Path("runs/tlc"))
    parser.add_argument("--download", action="store_true", help="Fetch missing files from the official TLC distribution.")
    args = parser.parse_args()
    result = run(args.cache, args.out, args.download)
    for name, score in result["models"].items():
        print(f"{name}: {score['mae_minutes']:.3f} min MAE, {score['upper_promise_coverage']:.2%} coverage")


if __name__ == "__main__":
    main()
