# Does trade flow help predict BTC spot returns?

Two questions matter here. Does trade flow improve the forecast? Does the signal survive even a small trading cost? On 25,942 held-out hours, adding flow increased Brier loss from **0.25064 to 0.25125**. The resulting long-or-flat rule went from **+4.41%** annualized arithmetic return before costs to **−15.95%** at 1 bp per buy or sell.

![Cost sensitivity of the long-or-flat strategies](results/cost_sensitivity.png)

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
