"""Calibrate BTC/ETH/SOL direction probabilities on 2024 labels, then freeze."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from research import fit_model, paired_interval
from transfer import (MARKETS, PRICE_ACTIVITY, FLOW, REVIEWED_MANIFEST, load_inputs,
                      feature_frame, split)

EPS = 1e-6


def logit(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError('predictions must be a one-dimensional array of finite probabilities')
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(validation_probability, validation_label):
    """Regularized sigmoid calibration; inputs must be from validation only."""
    return LogisticRegression(C=1., max_iter=1000).fit(logit(validation_probability), validation_label)


def reliability_table(validation_probability, test_probability, test_label, bins=10):
    """Freeze quantile bin edges on validation predictions; never use test labels to bin."""
    p = np.asarray(test_probability)
    y = np.asarray(test_label, dtype=float)
    if len(p) != len(y) or not len(p) or bins < 2:
        raise ValueError('invalid calibration sample or bin count')
    interior = np.unique(np.quantile(validation_probability, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.r_[0., interior[(interior > 0.) & (interior < 1.)], 1.]
    assigned = np.searchsorted(edges[1:-1], p, side='right')
    rows = []
    for bucket in range(len(edges) - 1):
        mask = assigned == bucket
        if mask.any():
            rows.append({'bin': bucket, 'lower': edges[bucket], 'upper': edges[bucket + 1],
                         'hours': int(mask.sum()), 'mean_probability': p[mask].mean(),
                         'observed_up_rate': y[mask].mean()})
    return rows


def score(target, panel, models):
    train, validation, test = panel[target]
    y = test['forward_return'].gt(0).to_numpy()
    v = validation['forward_return'].gt(0).to_numpy()
    periods = [('all', np.ones(len(test), dtype=bool))]
    periods += [(str(year), test.index.year == year) for year in sorted(set(test.index.year))]
    predictions = {'training_up_rate': np.full(len(test), train['forward_return'].gt(0).mean()),
                   'validation_up_rate': np.full(len(test), v.mean())}
    contrasts, reliability, parameters, metrics = [], [], [], []
    for origin in ([target] if target == 'BTCUSDT' else [target, 'BTCUSDT']):
        for variant, columns in [('price', PRICE_ACTIVITY), ('flow', PRICE_ACTIVITY + FLOW)]:
            model = models[origin, variant]
            validation_probability = model.predict_proba(validation[columns])[:, 1]
            raw = model.predict_proba(test[columns])[:, 1]
            calibrator = fit_calibrator(validation_probability, v)
            adjusted = calibrator.predict_proba(logit(raw))[:, 1]
            adjusted_validation = calibrator.predict_proba(logit(validation_probability))[:, 1]
            key = ('local' if origin == target else 'btc_transfer') + '_' + variant
            predictions[key + '_raw'] = raw
            predictions[key + '_sigmoid'] = adjusted
            parameters.append({'market': target, 'model': key, 'training_market': origin,
                               'validation_hours': len(v), 'validation_up_rate': v.mean(),
                               'intercept': float(calibrator.intercept_[0]),
                               'slope': float(calibrator.coef_[0, 0])})
            diff = pd.Series((raw - y)**2 - (adjusted - y)**2, index=test.index)
            lo, hi = paired_interval(diff)
            contrasts.append({'market': target, 'model': key, 'hours': len(y),
                              'brier_improvement': diff.mean(), 'ci_low': lo, 'ci_high': hi})
            for method, vprob, tprob in [('raw', validation_probability, raw),
                                         ('sigmoid', adjusted_validation, adjusted)]:
                reliability.extend({'market': target, 'model': key, 'method': method, **row}
                                   for row in reliability_table(vprob, tprob, y))
    for period, mask in periods:
        for method, p in predictions.items():
            metrics.append({'market': target, 'period': period, 'model': method, 'hours': int(mask.sum()),
                            'mean_probability': p[mask].mean(), 'observed_up_rate': y[mask].mean(),
                            'brier': brier_score_loss(y[mask], p[mask]),
                            'log_loss': log_loss(y[mask], np.clip(p[mask], EPS, 1 - EPS), labels=[0, 1]),
                            'auc': roc_auc_score(y[mask], p[mask])})
    return metrics, contrasts, reliability, parameters


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/binance-transfer'))
    parser.add_argument('--manifest', type=Path, default=REVIEWED_MANIFEST)
    parser.add_argument('--output', type=Path, default=Path('results/calibration'))
    args = parser.parse_args()
    bars, sources = load_inputs(args.data, args.manifest)
    panel = {market: split(feature_frame(frame)) for market, frame in bars.items()}
    outcomes = [[], [], [], []]
    with threadpool_limits(limits=2):
        models = {(market, variant): fit_model(parts[0], columns)
                  for market, parts in panel.items()
                  for variant, columns in [('price', PRICE_ACTIVITY), ('flow', PRICE_ACTIVITY + FLOW)]}
        for market in MARKETS:
            for collected, result in zip(outcomes, score(market, panel, models)):
                collected.extend(result)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(['metrics', 'paired_brier', 'reliability', 'calibration_parameters'], outcomes):
        pd.DataFrame(rows).to_csv(args.output / f'{name}.csv', index=False, float_format='%.8f')
    (args.output / 'run.json').write_text(json.dumps({
        'train_end_exclusive': '2024-01-01', 'calibration_end_exclusive': '2025-01-01',
        'test_start': '2025-01-01', 'test_last_archive': '2026-11',
        'architectures': ['price/activity', 'price/activity + taker flow'],
        'calibrator': 'LogisticRegression(C=1) on validation logits',
        'sources_verified_against_manifest': bool(args.manifest.exists()),
        'archives': len(sources), 'test_hours_per_market': {m: len(p[2]) for m, p in panel.items()},
        'note': 'Retrospective extension of the previously examined cross-market benchmark; no fresh independent holdout.'
    }, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    pairs = outcomes[1]
    for i, row in enumerate(pairs):
        ax.hlines(i, 10000 * row['ci_low'], 10000 * row['ci_high'], color='#185a83', lw=1.5)
        ax.scatter(10000 * row['brier_improvement'], i, color='#185a83', zorder=3)
    ax.axvline(0, linestyle='--', color='0.5')
    ax.set_yticks(range(len(pairs)), [f"{r['market'][:-4]} · {r['model'].replace('_', ' ')}" for r in pairs])
    ax.invert_yaxis(); ax.set_xlabel('Raw minus calibrated Brier loss (×10⁻⁴); positive favors calibration')
    ax.set_title('Frozen sigmoid calibration: paired whole-week bootstrap')
    fig.savefig(args.output / 'brier_contrasts.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
