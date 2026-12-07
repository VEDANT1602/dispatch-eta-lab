import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dispatch_eta.taxi import (
    FEATURES, ROOT, SOURCE_COLUMNS, history_median, prepare, promise_buffer, source_file, totals,
)


class TaxiTest(unittest.TestCase):
    def test_month_bounds_and_label_maturity(self):
        pickup, dropoff, location = SOURCE_COLUMNS
        rows = pd.DataFrame({
            pickup: pd.to_datetime(["2024-07-01 09:00", "2024-07-31 23:55", "2024-07-02 09:00",
                                    "2024-08-01 12:00", "2024-07-03 12:00", "2024-07-04 12:00", None]),
            dropoff: pd.to_datetime(["2024-07-01 13:00", "2024-08-01 00:00", "2024-07-02 09:00",
                                     "2024-08-01 12:15", None, "2024-07-04 12:15", None]),
            location: [265, 7, 7, 7, 7, 82, 7],
            "DOLocationID": [1] * 7, "trip_distance": [100] * 7,
        })
        saved, audit = prepare(rows, "2024-07", "2024-08-01")
        self.assertEqual(audit["outcome_pending_at_freeze"], 1)
        self.assertEqual(audit["missing_or_nonpositive_duration"], 2)
        self.assertEqual(audit["outside_file_month_or_missing_pickup"], 2)
        self.assertEqual(audit["included_over_180_minutes"], 1)
        self.assertEqual(saved.zone.tolist(), [0, 82])
        self.assertEqual(saved.minutes.tolist(), [240, 15])
        self.assertEqual(FEATURES, ["zone", "hour", "weekday"])
        other, _ = prepare(rows.assign(DOLocationID=264, trip_distance=0), "2024-07", "2024-08-01")
        pd.testing.assert_frame_equal(saved, other)

    def test_historical_median_has_sparse_cell_fallback(self):
        train = pd.DataFrame({"zone": [1, 1, 1, 1, 2], "hour": [7, 7, 7, 9, 7],
                              "weekday": [0, 1, 6, 0, 0], "minutes": [10, 12, 28, 26, 50]})
        query = pd.DataFrame({"zone": [1, 1, 1, 70], "hour": [7, 7, 19, 12], "weekday": [0, 6, 0, 6]})
        result = history_median(train, query, min_cell=2)
        np.testing.assert_array_equal(result, [11, 12, 19, 26])
        np.testing.assert_array_equal(history_median(train, query.iloc[::-1], 2), result[::-1])

    def test_calibration_uses_signed_noninterpolated_rank(self):
        self.assertEqual(promise_buffer([8, 9, 10, 11], [10] * 4, 0.6), 0)
        self.assertEqual(promise_buffer([8, 9, 10, 11], [10] * 4, 0.8), 1)
        with self.assertRaises(ValueError):
            promise_buffer([1], [1], .9)
        with self.assertRaises(ValueError):
            promise_buffer([1, np.nan], [1, 1], .5)

    def test_upper_bound_accounts_for_misses_ties_and_slack(self):
        result = totals([1, 3, 8], [2, 1, 4], 2)
        self.assertEqual(result, {"count": 3, "sum_absolute_error_minutes": 7,
                                  "covered": 2, "sum_late_minutes": 2, "sum_slack_minutes": 3})

    def test_cache_checks_publisher_file_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            path = cache / "green_tripdata_2024-07.parquet"
            digest = hashlib.sha256(b"known bytes").hexdigest()
            with self.assertRaises(FileNotFoundError):
                source_file(cache, "2024-07", digest, "", False)
            path.write_bytes(b"known bytes")
            self.assertEqual(source_file(cache, "2024-07", digest, "", False), path)
            path.write_bytes(b"changed bytes")
            with self.assertRaisesRegex(ValueError, "pinned digest"):
                source_file(cache, "2024-07", digest, "", False)

    def test_published_counts_reconcile(self):
        base = ROOT / "reports" / "tlc"
        summary = json.loads((base / "metrics.json").read_bytes())
        daily = pd.read_csv(base / "daily.csv")
        for counts in summary["row_audit"].values():
            rejected = sum(counts[k] for k in ["outside_file_month_or_missing_pickup", "missing_or_nonpositive_duration",
                                                "outcome_pending_at_freeze"])
            self.assertEqual(counts["source_rows"], counts["included"] + rejected)
        august = summary["row_audit"]["2024-08"]
        for model, score in summary["models"].items():
            rows = daily[daily.model == model]
            self.assertEqual(len(rows), 31)
            self.assertEqual(rows.date.nunique(), 31)
            self.assertEqual(score["count"], august["included"])
            for field in ["count", "covered", "sum_absolute_error_minutes", "sum_late_minutes", "sum_slack_minutes"]:
                self.assertAlmostEqual(rows[field].sum(), score[field], places=6)
            short = score["up_to_180min_sensitivity"]
            self.assertEqual(short["count"] + august["included_over_180_minutes"], score["count"])
            self.assertAlmostEqual(score["upper_promise_coverage"], score["covered"] / score["count"])
            self.assertAlmostEqual(score["mae_minutes"], score["sum_absolute_error_minutes"] / score["count"])
