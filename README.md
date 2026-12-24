# Does trade flow help predict BTC spot returns?

Two questions matter here. Does trade flow improve the forecast? Does the signal survive even a small trading cost? On 25,942 held-out hours, adding flow increased Brier loss from **0.25064 to 0.25125**. The resulting long-or-flat rule went from **+4.41%** annualized arithmetic return before costs to **−15.95%** at 1 bp per buy or sell.

![Cost sensitivity of the long-or-flat strategies](results/cost_sensitivity.png)

See the [cross-market transfer experiment](#cross-market-transfer) for results on official Binance BTC, ETH, and SOL bars.

## Experiment

- **Source.** [Hugging Face BTCUSDT spot bars](https://huggingface.co/datasets/vaquum/binance_btcusdt_30m_klines), pinned in code with SHA-256 verification. The bars download at run time. The repository includes code, test metrics and the cost-sensitivity figure.
- **Timeline.** At 12:30 UTC, the strategy sees the completed 12:00–12:30 bar. Entry is marked at 13:00 and exit at 14:00, both on bar opens. The next 30-minute input bar is unavailable to the signal. Missing bars stay missing on the time grid and a position is liquidated if its next hourly observation is missing.
- **Ablation.** Same fixed gradient-boosted classifier with returns, rolling volatility, bar range and volume surprise, then with the dataset’s maker count ratio, maker-volume share, rolling maker-volume share and trade-count surprise. An unconditional training-set up rate provides a calibration benchmark. The maker fields are treated as published proxies. Validating their relationship to aggressor direction would require raw trade flags.
- **Split.** 2020–2022 for training, 2023 for validation, 2024–16 December 2026 for testing. Legs extending across a training or validation boundary are excluded from that split. Forecast probabilities are evaluated across all held-out hours, independently of the trading rule.
- **Execution proxy.** Long or flat. Each model trades at a threshold set to the 90th percentile of its 2023 scores. The momentum comparator uses the same percentile rule on the trailing two-hour return. Discrete entry and exit cost tests sweep 0, 1, 3, 5 and 10 bp per side. The bar-open proxy omits market impact, depth, and queue position.

## Holdout results

| Model | ROC AUC | Brier loss | Annualized net mean at 1 bp per side | Exposure |
|---|---:|---:|---:|---:|
| Training-set up rate | 0.5000 | **0.25001** | — | — |
| Price and activity | 0.5180 | 0.25064 | −9.92% | 11.66% |
| Price, activity and flow | 0.5171 | 0.25125 | −15.95% | 16.59% |
| Momentum rule | — | — | −12.49% | 13.33% |
| Buy and hold | — | — | +12.72% | 100% |

Positive Brier improvement favors the model with flow. The observed difference is **−0.000612**, with a whole-week bootstrap 95% interval of **[−0.001033, −0.000217]**. The test period has uneven market regimes and one instrument. Trade exposures also drifted apart after 2023. Execution returns therefore describe these fixed policies, while the paired Brier comparison isolates forecast quality.

## Reproduce

```bash
python -m pip install -r requirements.txt
python research.py
python -m unittest -q
```

[Forecast metrics](results/forecast.csv) · [Cost sweep](results/execution.csv) · [Run metadata](results/run.json)

Code and write-up prepared with AI assistance, December 2026.

## Cross-market transfer

Does a probability model fitted on BTC work on ETH and SOL? A second experiment uses 213 [official Binance spot archives](https://github.com/binance/binance-public-data#klines) for BTCUSDT, ETHUSDT, and SOLUSDT. The raw hourly bars provide taker-buy volume directly.

- **Train:** 2021–2023. Fit the same classifier with and without taker imbalance on each market.
- **Set thresholds:** 2024. The long-or-flat rule uses the 90th percentile of each model's scores on its target market. This step uses no target labels. The BTC model weights are frozen for both transfers.
- **Test:** January 2025–November 2026. There are 16,773 held-out hours per market. After the signal hour closes, wait one complete hour, then hold from the next open to the following open. Labels that reach into another split are left out of the earlier split.
- **Compare:** A constant probability estimated from training, the same-market models, BTC-trained models on ETH and SOL, and a buy-and-hold trading benchmark. Long-or-flat results are reported with 0, 1, 3, 5 and 10 bp per side.

![Paired whole-week bootstrap intervals for the effect of adding taker flow](results/transfer/flow_ablation.png)

Adding taker-flow features raised Brier loss in **all five model comparisons**. Every 95% interval includes zero, and the constant training up-rate had the lowest Brier loss in each market. At **1 bp per side**, all four BTC-trained rules transferred to ETH and SOL had negative annualized arithmetic net returns. The least negative was the flow model on SOL at **−4.60%**. The test covers three pairs on one exchange and uses bar opens as execution proxies.

From the repo root, after installing the dependencies above:

```bash
python transfer.py
python -m unittest -q
```

[Forecasts by year](results/transfer/forecasts.csv) · [Flow comparisons and intervals](results/transfer/flow_ablation.csv) · [Cost sweep](results/transfer/execution.csv) · [Source hashes](results/transfer/sources.csv)

## Can calibrated probabilities improve cross-market forecasting?

The raw probabilities were overconfident relative to their weak ranking signal. Fit a separate regularized sigmoid calibrator on the logits of each model's **2024 validation** probabilities and target-market labels, then freeze it for 2025–November 2026. Compare against both a 2021–2023 constant up-rate and a constant up-rate from 2024. The BTC-trained classifier itself remains unchanged for transfers, but the calibrator now uses target-market validation labels; this is supervised transfer calibration, not zero-shot transfer. Reliability bins are also fixed by validation prediction quantiles.

![Paired Brier loss changes after sigmoid calibration](results/calibration/brier_contrasts.png)

| Market | Local price/activity raw → calibrated Brier | Local flow raw → calibrated Brier | Training constant Brier |
|---|---:|---:|---:|
| BTC | 0.251389 → 0.250025 | 0.251881 → 0.250069 | 0.250037 |
| ETH | 0.250819 → 0.249813 | 0.251241 → 0.249926 | 0.249993 |
| SOL | 0.250655 → 0.249925 | 0.250973 → 0.249958 | 0.250046 |

Calibration reduced Brier loss in **all 10** local/transfer model comparisons. The individual paired whole-week bootstrap 95% intervals are positive (not adjusted for multiple comparisons, and markets share many common shocks). Nine calibrated models beat the constant training rate numerically, although the margin was small: the largest reduction versus that constant was 0.000222 on the BTC-to-SOL price model. Fitted sigmoid slopes were all positive and ranged from 0.258 to 0.565; they shrink extreme predicted odds. ROC AUC is unchanged because each fitted transform is strictly monotone. More reliable probabilities therefore do not create new ranking information or improve a percentile-based trading rule with its threshold transformed consistently. The original cost results remain unchanged.

This is a retrospective extension on the same held-out periods already examined in the transfer study, not a new independent test. The next step would be a fresh out-of-period validation of probability forecasts and execution economics, rather than adding more model complexity. The data panel contains 213 public Binance monthly archives with pinned hashes.

```bash
python calibration.py
python -m unittest -q
```

[Scores and year breakdown](results/calibration/metrics.csv) · [Paired loss intervals](results/calibration/paired_brier.csv) · [Frozen sigmoid coefficients](results/calibration/calibration_parameters.csv) · [Reliability bins](results/calibration/reliability.csv) · [Run metadata](results/calibration/run.json)

## Minute-snapshot order-book directional benchmark

A separate [microstructure research module](microstructure/) tests a temporal Conv1D ensemble against logistic and boosting baselines on 4,515 chronological Coinbase BTC order-book snapshots (5-minute target after a 2-minute delay). It uses pinned CC0 data, strict gap/partition checks, hourly-block uncertainty and nonoverlapping quote-crossing cost diagnostics. The neural model did not beat simple baselines; the standalone report shows why. This is a new December 2026 experiment, not part of the hourly Binance results above.
