# Time-delay benchmark on a BTC limit-order book

**Can short-horizon direction forecasting benefit from a temporal neural model once the feature clock, execution delay, and data splits are explicit?**

This is a new December 2026 experiment using historical market observations. It uses no proprietary data and makes no claim to a historical contest submission, actual fills, or profitable live trading. It complements the hourly trade-flow work with an independent, minute-snapshot Coinbase BTC order-book study.

## Result

| Model | Validation log loss ↓ | Test log loss ↓ | Test macro F1 ↑ | Test balanced accuracy ↑ | Test AUC (macro OVR) ↑ |
|---|---:|---:|---:|---:|---:|
| Train class prior | **0.94246** | 0.93996 | 0.20202 | 0.33333 | 0.50000 |
| Logistic, last snapshot | 0.94247 | **0.93362** | 0.29760 | 0.34098 | 0.53935 |
| Logistic, 12-step sequence | 0.95018 | 0.94284 | **0.32690** | **0.34644** | **0.54519** |
| Histogram gradient boosting, sequence | 0.99073 | 0.99874 | 0.30932 | 0.33711 | 0.52543 |
| Temporal Conv1D ensemble, three seeds | 0.94632 | 0.94163 | 0.32284 | 0.33985 | 0.53844 |

All test rows use the same timeline; individual neural-seed results and early-stopping traces are in [metrics.json](results/metrics.json). The CNN improves macro F1 over the static logistic model, but does not outperform the sequence logistic model. Its probabilities are worse than static logistic on log loss: paired mean difference +0.00802, approximate 95% UTC-hour-block bootstrap interval [+0.00203, +0.01432] over 82 hourly blocks. This interval is diagnostic only; repeated observations in adjacent blocks may still be dependent, and the sample covers only four test dates.

The frozen long-only quote-crossing rule selects when P(up) − P(down) > 0.10, on a fixed seven-minute decision grid. The CNN selects 143 of 645 non-overlapping opportunities and averages **−12.90 bps** per round trip under an illustrative extra 1 bp/side cost. Sequence logistic: 184 trades, −8.14 bps; snapshot logistic: 8 trades, +28.92 bps (too few signals to establish reliable profitability). These are quote-mark diagnostics, not a realized P&amp;L backtest. The fixed grid avoids overlapping exposures; actual top-of-book depth, line latency, fills, market impact and borrowing are unknown. No hyperparameters are changed after looking at the test set.

## Research design

| Partition | UTC dates | Examples | Down / flat / up |
|---|---|---:|---|
| Train | Apr 7–13, 2021 | 8,647 | 3,753 / 1,041 / 3,853 |
| Validation | Apr 14–15 | 2,640 | 1,220 / 246 / 1,174 |
| Test | Apr 16–19 | 4,515 | 2,141 / 411 / 1,963 |

- The source contains 17,113 one-minute snapshots across 13 UTC dates. A sample is dropped if any required minute is missing or if its lookback/entry/exit crosses a partition boundary. No gap is forward-filled. There are 68 discontinuities between adjacent minute bins.
- At feature row `t`, construct a trailing 12-row sequence. Each row has only eight point-in-time features: last midpoint return, spread, top 1/5/10 bid-ask notional imbalance, total top-5 log-depth, and two book-width measures. We omit flow columns whose reporting convention is not verified. The source's timestamp and minute are checked independently.
- Assume the source row is not available until at least 60 seconds after its timestamp. The entry proxy is snapshot `t+2` and exit is `t+7`, giving a five-minute midpoint horizon. Label down below −2 bps, up above +2 bps, else flat. Entry must be at least 60 seconds after the feature anchor. A return feature requires its previous row to lie inside the partition too.
- Scale only on training examples; no full-dataset normalization, randomly split windows, future returns as features, or early stopping on test. The benchmark uses overlapping labels inside partitions for classification, so examples are not independent. Quote diagnostics use nonoverlapping fixed decisions.
- The neural model uses a shared temporal convolution with kernel width 3 and 12 filters, ReLU, a 24-unit dense hidden layer, and a three-way softmax. It is implemented in NumPy with analytic gradients, minibatch Adam, and separate validation-driven early stopping for seeds 17/23/42. Their probabilities are averaged with equal weights. The test compares the same candidate set and predeclared decisions; there is no test tuning.

## Reproduce

Python 3.12. Run from this directory, or `cd microstructure` from the repository root.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py
```

The benchmark downloads the 9.6 MB source archive (if absent), verifies its exact SHA-256 digest, trains all models and regenerates these reports. The raw archive is never committed. The eight unit tests cover delay/horizon boundaries, gaps, future feature isolation, chronology, train-only scaling, nonoverlapping quote diagnostics, probability normalization, and analytic gradients checked by finite differences. Runtime and numerical precision can vary across BLAS implementations.

- [Machine-readable model results, individual seeds and block-bootstrap intervals](results/metrics.json)
- [Per-day metrics](results/day_metrics.csv)
- [Up-class probability reliability bins](results/up_calibration.csv)

## Attribution and scope

Original dataset: Martin Søgaard Nielsen, [High Frequency Crypto Limit Order Book Data, v1, BTC_1min.csv](https://www.kaggle.com/datasets/martinsn/high-frequency-crypto-limit-order-book-data). Publisher-declared license: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); publisher reports source Coinbase WebSocket snapshots. The same unmodified CSV ZIP is mirrored with documented provenance by [XinranSong/nanojev-coinbase-btc-direction-v2](https://huggingface.co/datasets/XinranSong/nanojev-coinbase-btc-direction-v2/tree/1c816168ac67f2c3655a2a9383227cdbcff32c6b/trading/raw), revision `1c816168ac67f2c3655a2a9383227cdbcff32c6b`. This study independently builds features, labels, splits and models from that raw snapshot archive; no prepared labels, source model, weights or other project's code are reused.

The observed sample is minute-resolved, not exchange event-level or nanosecond HFT data. It represents one market and a short period in April 2021. It cannot establish current generalization, order execution performance or profitability. This is non-production educational research, not investment advice.


Research code and write-up prepared with AI assistance.
