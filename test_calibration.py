import unittest
import numpy as np
import pandas as pd
from calibration import fit_calibrator, logit, reliability_table, score
from transfer import PRICE_ACTIVITY, FLOW


class CalibrationTests(unittest.TestCase):
    def test_logit_is_finite_at_boundary(self):
        self.assertTrue(np.isfinite(logit([0., .5, 1.])).all())
        self.assertEqual(logit([.5])[0, 0], 0.)
        with self.assertRaises(ValueError):
            logit([1.1])

    def test_frozen_calibrator_predicts_without_labels(self):
        p = np.repeat([.2, .4, .6, .8], 20)
        y = np.hstack([np.r_[np.ones(k), np.zeros(20-k)] for k in (3, 7, 13, 17)])
        calibrator = fit_calibrator(p, y)
        scores = calibrator.predict_proba(logit([.1, .9]))[:, 1]
        self.assertTrue(scores[0] < scores[1])
        np.testing.assert_array_equal(scores, calibrator.predict_proba(logit([.1, .9]))[:, 1])

    def test_reliability_uses_validation_bins_and_preserves_every_test_row(self):
        v = [.2, .3, .4, .5]
        test = [.0, .35, .9, 1.]
        a = reliability_table(v, test, [0, 0, 1, 1], bins=2)
        b = reliability_table(v, test, [1, 1, 0, 0], bins=2)
        self.assertEqual(sum(r['hours'] for r in a), len(test))
        self.assertEqual(a[0]['upper'], .35)
        self.assertEqual([(r['lower'], r['upper'], r['hours']) for r in a],
                         [(r['lower'], r['upper'], r['hours']) for r in b])


    def test_scoring_keeps_calibration_parameters_fixed_under_test_label_changes(self):
        class DummyModel:
            def predict_proba(self, frame):
                p = frame['ret_1h'].to_numpy()
                return np.column_stack([1-p, p])

        def part(start):
            idx = pd.date_range(start, periods=48, freq='h', tz='UTC')
            p = np.tile([.25, .75], 24)
            cols = {k: p for k in PRICE_ACTIVITY + FLOW}
            return pd.DataFrame({**cols, 'forward_return': np.tile([-.01, .01], 24)}, index=idx)

        train, validation, test = [part(f'{y}-01-01') for y in (2023, 2024, 2025)]
        models = {('BTCUSDT', v): DummyModel() for v in ('price', 'flow')}
        result = score('BTCUSDT', {'BTCUSDT': (train, validation, test)}, models)
        changed = test.assign(forward_return=-test['forward_return'])
        revised = score('BTCUSDT', {'BTCUSDT': (train, validation, changed)}, models)
        self.assertEqual(result[3], revised[3])
        self.assertNotEqual(result[1], revised[1])


if __name__ == '__main__':
    unittest.main()
