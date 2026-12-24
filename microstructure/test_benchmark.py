import unittest
import numpy as np
import pandas as pd

from benchmark import build_samples, Scaler, TemporalCNN, quote_diagnostic


def synthetic_frame(n=90):
    df = pd.DataFrame({"system_time": pd.date_range("2020-01-01", periods=n, freq="min", tz="UTC").astype(str),
                       "midpoint": 100 + .02*np.arange(n), "spread": np.full(n, .01)})
    for side in ("bids", "asks"):
        for i in range(10):
            df[f"{side}_notional_{i}"] = 100. + i + np.arange(n)
        for i in (4, 9):
            df[f"{side}_distance_{i}"] = (-1 if side == "bids" else 1) * (i+1)*1e-4
    return df


class ChronologicalTests(unittest.TestCase):
    def test_strict_windows_and_delay(self):
        df = synthetic_frame()
        s = build_samples(df, "2020-01-01", "2020-01-02", lookback=4, delay=2, horizon=5)
        self.assertEqual(len(s["y"]), 90-4-2-5)
        np.testing.assert_array_equal(s["entry_minute"]-s["decision_minute"], 2)
        np.testing.assert_array_equal(s["exit_minute"]-s["entry_minute"], 5)
        np.testing.assert_array_equal(s["decision_minute"]-s["first_minute"], 4)
        self.assertTrue(np.all(s["y"] == 2))

    def test_gap_cannot_be_crossed(self):
        df = synthetic_frame().drop(index=30).reset_index(drop=True)
        s = build_samples(df, "2020-01-01", "2020-01-02", lookback=4, delay=2, horizon=5)
        gap = int(pd.Timestamp("2020-01-01T00:30:00Z").value//(60*10**9))
        self.assertFalse(np.any((s["first_minute"] < gap) & (s["exit_minute"] > gap)))

    def test_future_changes_do_not_change_features(self):
        df = synthetic_frame()
        before = build_samples(df, "2020-01-01", "2020-01-02", lookback=4, delay=2, horizon=5)
        # Earliest window ends at row 4, while its target uses rows 6 and 11.
        df.loc[11, "midpoint"] *= .9
        after = build_samples(df, "2020-01-01", "2020-01-02", lookback=4, delay=2, horizon=5)
        np.testing.assert_array_equal(before["x"][0], after["x"][0])
        self.assertNotEqual(before["y"][0], after["y"][0])

    def test_partition_has_no_crossing(self):
        df = synthetic_frame(2880)
        a = build_samples(df, "2020-01-01", "2020-01-02")
        b = build_samples(df, "2020-01-02", "2020-01-03")
        self.assertLess(a["exit_minute"].max(), b["first_minute"].min())

    def test_normalization_fitted_on_train_only(self):
        train = np.arange(60).reshape(5, 6, 2).astype(float)
        val = train + 100
        s = Scaler().fit(train)
        self.assertTrue(np.allclose(s.transform(train).mean((0, 1)), 0))
        mu = s.mean.copy()
        _ = s.transform(val)
        np.testing.assert_array_equal(mu, s.mean)

    def test_quote_proxy_diagnostic_has_nonoverlap(self):
        df = synthetic_frame()
        s = build_samples(df, "2020-01-01", "2020-01-02")
        p = np.tile([0., .1, .9], (len(s["y"]), 1))
        m = quote_diagnostic(s, p)
        self.assertEqual(m["long_signals"], m["nonoverlap_opportunities"])
        self.assertAlmostEqual(m["quote_crossing_mean_bps"]-2,
                               m["net_mean_bps_per_roundtrip"]["1"])


class TemporalCNNTests(unittest.TestCase):
    def test_gradients_against_finite_difference(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(4, 6, 3))
        y = np.array([0, 1, 2, 1])
        cnn = TemporalCNN(6, 3, 5, filters=2, hidden=4)
        loss, grad = cnn.loss_grad(x, y)
        self.assertGreater(loss, 0)
        eps = 1e-6
        for key, arr in cnn.params.items():
            for ix in list(np.ndindex(arr.shape))[:4]:
                old = arr[ix]
                arr[ix] = old+eps
                plus = cnn.loss_grad(x, y)[0]
                arr[ix] = old-eps
                minus = cnn.loss_grad(x, y)[0]
                arr[ix] = old
                self.assertAlmostEqual((plus-minus)/(2*eps), grad[key][ix], places=5, msg=key)

    def test_probabilities_are_normalized(self):
        x = np.random.default_rng(2).normal(size=(9, 6, 3))
        p = TemporalCNN(6, 3, 5).predict_proba(x)
        self.assertEqual(p.shape, (9, 3))
        self.assertTrue(np.all(p > 0))
        np.testing.assert_allclose(p.sum(1), 1)


if __name__ == "__main__":
    unittest.main()

