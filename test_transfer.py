import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from transfer import (
    FLOW, PRICE_ACTIVITY, TEST_START, VALIDATION_START, feature_frame, fetch_archive, split,
)


class TransferTests(unittest.TestCase):
    def test_feature_clock_and_execution(self):
        time = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
        p = np.arange(len(time), dtype=float) + 100
        bars = pd.DataFrame({
            "time": time, "open": p, "close": p + 1, "low": p - 1, "high": p + 2,
            "volume": p, "trades": p + 10, "taker_buy_volume": 0.6 * p,
        })
        features = feature_frame(bars)
        self.assertAlmostEqual(features.loc[time[30], "forward_return"], p[33] / p[32] - 1)
        self.assertAlmostEqual(features.loc[time[30], "taker_imbalance_6h"], 0.2)
        edited = bars.copy()
        edited.loc[31:, "open"] *= 1.5
        edited.loc[31:, "taker_buy_volume"] *= 0.5
        altered = feature_frame(edited)
        pd.testing.assert_series_equal(features.loc[time[30], PRICE_ACTIVITY + FLOW],
                                       altered.loc[time[30], PRICE_ACTIVITY + FLOW])
        self.assertNotIn(time[30], feature_frame(bars.drop(31)).index)

    def test_purge_label_overlap_at_both_boundaries(self):
        delta = pd.Timedelta(hours=3)
        idx = pd.DatetimeIndex([
            VALIDATION_START - 2*delta, VALIDATION_START - delta,
            VALIDATION_START, TEST_START - delta, TEST_START,
        ])
        frame = pd.DataFrame({"exit_at": idx + delta}, index=idx)
        train, validation, test = split(frame)
        self.assertEqual(list(train.index), [idx[0]])
        self.assertEqual(list(validation.index), [idx[2]])
        self.assertEqual(list(test.index), [idx[4]])

    def test_public_archive_timestamp_units_and_snapshot_check(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for month, timestamp in [("2024-01", 1704067200000), ("2025-01", 1735689600000000)]:
                name = f"BTCUSDT-1h-{month}"
                path = cache / f"{name}.zip"
                with ZipFile(path, "w") as archive:
                    archive.writestr(f"{name}.csv",
                                     f"{timestamp},10,12,9,11,100,0,1100,10,60,650,0\n")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                bars, source = fetch_archive(cache, "BTCUSDT", month, {path.name: digest})
                self.assertEqual(bars["time"].iloc[0], pd.Timestamp(f"{month}-01", tz="UTC"))
                self.assertEqual(source["sha256"], digest)
                with self.assertRaisesRegex(ValueError, "benchmark snapshot"):
                    fetch_archive(cache, "BTCUSDT", month, {path.name: "0" * 64})


if __name__ == "__main__":
    unittest.main()
