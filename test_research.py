import unittest

import numpy as np
import pandas as pd

from research import FLOW, PRICE, features, simulate


class SignalTimingTests(unittest.TestCase):
    def setUp(self):
        time = pd.date_range("2024-01-01", periods=96, freq="30min", tz="UTC")
        p = np.arange(len(time), dtype=float) + 100
        self.bars = pd.DataFrame({
            "datetime": time, "open": p, "close": p + 1,
            "high": p + 2, "low": p - 1, "volume": p,
            "no_of_trades": p + 10, "maker_ratio": .4, "maker_volume": .6 * p,
        })
        self.signal = time[48]

    def test_feature_clock_and_execution_window(self):
        before = features(self.bars)
        edited = self.bars.copy()
        edited.loc[49:, ["open", "close", "high", "low"]] *= 1.5
        after = features(edited)
        pd.testing.assert_series_equal(before.loc[self.signal, PRICE + FLOW],
                                       after.loc[self.signal, PRICE + FLOW])
        self.assertAlmostEqual(
            before.loc[self.signal, "forward_return"],
            self.bars.loc[52, "open"] / self.bars.loc[50, "open"] - 1,
        )
        self.assertEqual(before.loc[self.signal, "exit_at"], self.bars.loc[52, "datetime"])

    def test_missing_bar_is_not_compressed(self):
        off_grid = self.bars.drop(51)
        self.assertNotIn(self.signal, features(off_grid).index)

    def test_turnover_marks_gap_and_last_liquidation(self):
        time = pd.to_datetime(["2024-01-01 01:00Z", "2024-01-01 02:00Z", "2024-01-01 04:00Z"])
        position = pd.Series([True, True, True], index=time)
        returns = pd.Series(0.0, index=time)
        net, trades = simulate(returns, position, 5)
        self.assertEqual(trades.tolist(), [1.0, 1.0, 2.0])
        self.assertAlmostEqual(net.sum(), -0.002)


if __name__ == "__main__":
    unittest.main()
