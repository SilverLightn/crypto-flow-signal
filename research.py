"""Chronological ablation of trade-flow features on Binance spot bars."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

REVISION = "7a3bd8372d9e368565a50bc74ded5db1a5b5e4de"
DATA_URL = (
    "https://huggingface.co/datasets/vaquum/binance_btcusdt_30m_klines/resolve/"
    f"{REVISION}/btcusdt_30m_kline_20200101_to_20261216.parquet"
)
DATA_SHA256 = "5634ceaa53f690973e35d906e09c75a78a69d4e6f35ca643e7b12c7dacb7e6cc"
PRICE = ["ret_30m", "ret_2h", "ret_12h", "rv_12h", "range_30m", "volume_surprise"]
FLOW = ["maker_count", "maker_quantity", "maker_quantity_2h", "trade_surprise"]
COSTS = (0, 1, 3, 5, 10)


def features(bars):
    """Preserve empty periods so shifting by a row also shifts by time."""
    bars = bars.set_index("datetime").sort_index()
    if bars.index.has_duplicates or (bars.index.minute % 30 != 0).any():
        raise ValueError("Expected distinct timestamps on the 30-minute grid")
    bars = bars.asfreq("30min")
    result = pd.DataFrame(index=bars.index)
    log_close = np.log(bars["close"])
    log_vol = np.log(bars["volume"])
    log_trades = np.log(bars["no_of_trades"])
    result["ret_30m"] = log_close.diff()
    result["ret_2h"] = log_close.diff(4)
    result["ret_12h"] = log_close.diff(24)
    result["rv_12h"] = result["ret_30m"].rolling(24).std()
    result["range_30m"] = np.log(bars["high"] / bars["low"])
    result["volume_surprise"] = log_vol - log_vol.shift().rolling(24).median()
    result["maker_count"] = bars["maker_ratio"].clip(0, 1) - 0.5
    result["maker_quantity"] = (bars["maker_volume"] / bars["volume"]).clip(0, 1) - 0.5
    result["maker_quantity_2h"] = result["maker_quantity"].rolling(4).mean()
    result["trade_surprise"] = log_trades - log_trades.shift().rolling(24).median()
    result["forward_return"] = bars["open"].shift(-4) / bars["open"].shift(-2) - 1
    result["exit_at"] = result.index + pd.Timedelta(hours=2)
    result = result.where(bars["open"].shift(-3).notna(), other=np.nan)
    return result.loc[result.index.minute == 0].replace([np.inf, -np.inf], np.nan).dropna()


def fit_model(train, columns):
    model = HistGradientBoostingClassifier(
        max_iter=160, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=160, l2_regularization=2.0, early_stopping=False,
        random_state=17,
    )
    return model.fit(train[columns], train["forward_return"] > 0)


def simulate(returns, position, cost_bps):
    position = position.astype(float)
    start = position.index.to_series().diff().ne(pd.Timedelta(hours=1))
    end = position.index.to_series().diff(-1).ne(-pd.Timedelta(hours=1))
    previous = position.shift(fill_value=0.0).mask(start, 0.0)
    # Force liquidation at the end of each continuously observed segment.
    trades = (position - previous).abs() + position.where(end, 0.0)
    net = position * returns - trades * cost_bps / 10_000
    return net, trades


def pnl_statistics(net, trades, position):
    equity = (1 + net).cumprod()
    return {
        "annualized_mean_pct": 100 * net.mean() * 365 * 24,
        "sharpe_rf_0": net.mean() / max(net.std(ddof=1), 1e-12) * np.sqrt(365 * 24),
        "max_drawdown_pct": 100 * (equity / equity.cummax().clip(lower=1) - 1).min(),
        "round_trips": int(trades.sum() / 2),
        "exposure_pct": 100 * position.mean(),
    }


def paired_interval(diff):
    # Resample whole UTC weeks to preserve within-week dependence and sample size.
    weeks = diff.groupby(pd.Grouper(freq="W-SUN"))
    blocks = np.column_stack((weeks.sum(), weeks.size()))
    rng = np.random.default_rng(42)
    boot = blocks[rng.integers(len(blocks), size=(4_000, len(blocks)))].sum(axis=1)
    return np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist()


def run(dataset, output):
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"Unexpected data SHA-256: {digest}")
    columns = ["datetime", "open", "high", "low", "close", "volume",
               "maker_ratio", "maker_volume", "no_of_trades"]
    bars = pd.read_parquet(dataset, columns=columns)
    bars["datetime"] = pd.to_datetime(bars["datetime"], utc=True)
    data = features(bars)
    validation_at = pd.Timestamp("2023-01-01", tz="UTC")
    test_at = pd.Timestamp("2024-01-01", tz="UTC")
    train = data.loc[data["exit_at"] < validation_at]
    validation = data.loc[(data.index >= validation_at) & (data["exit_at"] < test_at)]
    test = data.loc[data.index >= test_at]

    output.mkdir(parents=True, exist_ok=True)
    predictions = {}
    positions = {}
    for key, features_used in [("price_activity", PRICE), ("price_activity_flow", PRICE + FLOW)]:
        model = fit_model(train, features_used)
        probabilities = model.predict_proba(validation[features_used])[:, 1]
        threshold = float(np.quantile(probabilities, 0.90))
        predictions[key] = model.predict_proba(test[features_used])[:, 1]
        positions[key] = pd.Series(predictions[key] >= threshold, index=test.index)

    # Count imbalance and quantity imbalance are reported source fields. Price
    # momentum supplies an equally selective, sign-transparent benchmark.
    hurdle = float(validation["ret_2h"].quantile(0.90))
    positions["momentum"] = test["ret_2h"] >= hurdle
    positions["buy_hold"] = pd.Series(True, index=test.index)
    ret = test["forward_return"]
    target = ret > 0
    base_rate = np.full(len(test), (train["forward_return"] > 0).mean())
    score_rows = [{"model": "training_up_rate", "auc": 0.5,
                   "brier": brier_score_loss(target, base_rate)}]
    for key, values in predictions.items():
        score_rows.append({"model": key, "auc": roc_auc_score(target, values),
                           "brier": brier_score_loss(target, values)})
    pd.DataFrame(score_rows).to_csv(output / "forecast.csv", index=False, float_format="%.8f")
    difference = pd.Series(
        (predictions["price_activity"] - target.to_numpy()) ** 2
        - (predictions["price_activity_flow"] - target.to_numpy()) ** 2,
        index=test.index,
    )
    rows = []
    summary = {}
    for key, position in positions.items():
        summary[key] = {}
        for cost in COSTS:
            net, trades = simulate(ret, position, cost)
            stats = pnl_statistics(net, trades, position)
            rows.append({"strategy": key, "cost_bps_per_side": cost, **stats})
            summary[key][cost] = stats["annualized_mean_pct"]
    pd.DataFrame(rows).to_csv(output / "execution.csv", index=False, float_format="%.6f")
    metadata = {
        "dataset_revision": REVISION, "data_sha256": digest, "source_rows": len(bars),
        "train_hours": len(train), "validation_hours": len(validation), "test_hours": len(test),
        "first_test_signal_open_utc": str(test.index.min()), "last_test_exit_utc": str(test["exit_at"].max()),
        "positive_hours_pct": 100 * target.mean(),
        "flow_incremental_brier_improvement": float(difference.mean()),
        "flow_incremental_brier_improvement_week_bootstrap_ci95": paired_interval(difference),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7.1, 4), layout="constrained")
    for key in ["price_activity", "price_activity_flow", "momentum"]:
        ax.plot(COSTS, list(summary[key].values()), marker="o", label=key.replace("_", " "))
    ax.axhline(0, color="0.35", lw=1, linestyle="--")
    ax.set(title="An edge must survive transaction costs", xlabel="Cost per buy or sell (bp)",
           ylabel="Annualized arithmetic net return (%)")
    ax.legend(frameon=False)
    fig.savefig(output / "cost_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/btcusdt.parquet"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.data.is_file():
        args.data.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.data.with_suffix(".download")
        urlretrieve(DATA_URL, temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != DATA_SHA256:
            temporary.unlink()
            raise ValueError("Downloaded bytes disagree with the pinned snapshot")
        temporary.replace(args.data)
    with threadpool_limits(limits=2):
        run(args.data, args.output)


if __name__ == "__main__":
    main()
