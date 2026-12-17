"""Test whether a BTC-trained directional model transfers to ETH and SOL."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from research import COSTS, fit_model, paired_interval, pnl_statistics, simulate
from matplotlib import pyplot as plt

MARKETS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
MONTHS = pd.period_range("2021-01", "2026-11", freq="M")
ARCHIVE_ROOT = "https://data.binance.vision/data/spot/monthly/klines"
COLUMNS = [
    "timestamp", "open", "high", "low", "close", "volume", "close_timestamp",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote", "ignore",
]
PRICE_ACTIVITY = ["ret_1h", "ret_4h", "ret_24h", "rv_24h", "bar_range",
                  "volume_surprise", "trade_surprise"]
FLOW = ["taker_imbalance", "taker_imbalance_6h"]
VALIDATION_START = pd.Timestamp("2024-01-01", tz="UTC")
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
DEFAULT_OUT = Path("results/transfer")
REVIEWED_MANIFEST = Path(__file__).resolve().parent / DEFAULT_OUT / "sources.csv"


def fetch_archive(cache, market, month, expected):
    name = f"{market}-1h-{month}.zip"
    path = cache / name
    url = f"{ARCHIVE_ROOT}/{market}/1h/{name}"
    if path.exists():
        payload = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=30) as response:
                    payload = response.read()
                break
            except (HTTPError, URLError, TimeoutError) as exc:
                if attempt == 2 or isinstance(exc, HTTPError) and 400 <= exc.code < 500:
                    raise
                time.sleep(0.5 * (2**attempt))
    digest = hashlib.sha256(payload).hexdigest()
    if name in expected and digest != expected[name]:
        raise ValueError(f"{name} differs from the benchmark snapshot (SHA-256 {digest})")
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.namelist()
        if len(members) != 1 or members[0] != name.replace(".zip", ".csv"):
            raise ValueError(f"Unexpected member in {name}")
        with archive.open(members[0]) as csv:
            bars = pd.read_csv(csv, header=None, names=COLUMNS,
                               usecols=["timestamp", "open", "high", "low", "close",
                                        "volume", "trades", "taker_buy_volume"])
    epoch = bars.pop("timestamp")
    bars["time"] = pd.to_datetime(epoch.where(epoch < 10**14, epoch // 1000),
                                  unit="ms", utc=True)
    if bars.empty or not bars["time"].dt.strftime("%Y-%m").eq(str(month)).all():
        raise ValueError(f"Unexpected timestamps in {name}")
    if not path.exists():
        with NamedTemporaryFile(dir=cache, delete=False) as handle:
            partial = Path(handle.name)
            try:
                handle.write(payload)
                handle.close()
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
    return bars, {"market": market, "month": str(month), "filename": name,
                  "rows": len(bars), "sha256": digest, "source_url": url}


def load_inputs(cache, manifest_path):
    cache.mkdir(parents=True, exist_ok=True)
    planned = {(market, month) for market in MARKETS for month in MONTHS}
    expected = {}
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path, dtype=str)
        expected = dict(zip(manifest["filename"], manifest["sha256"]))
        expected_names = {f"{market}-1h-{month}.zip" for market, month in planned}
        if set(expected) != expected_names or len(expected) != len(manifest):
            raise ValueError("The reference manifest does not describe the planned panel")
    all_bars = {market: [] for market in MARKETS}
    sources = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(fetch_archive, cache, market, month, expected)
                   for market, month in sorted(planned)]
        for future in futures:
            bars, source = future.result()
            all_bars[source["market"]].append(bars)
            sources.append(source)
    return {market: pd.concat(parts, ignore_index=True)
            for market, parts in all_bars.items()}, pd.DataFrame(sources)


def feature_frame(bars):
    """Use the completed hour at t. Skip one hour and trade t+2 open to t+3 open."""
    bars = bars.set_index("time").sort_index()
    if bars.index.has_duplicates or not bars.index.floor("h").equals(bars.index):
        raise ValueError("Expected distinct timestamps at the start of UTC hours")
    if (bars[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Nonpositive price")
    volume = bars["volume"]
    taker = bars["taker_buy_volume"]
    if (volume < 0).any() or (taker < 0).any() or (taker > volume + 1e-8).any():
        raise ValueError("Impossible taker volume")
    bars = bars.asfreq("h")
    close = np.log(bars["close"])
    volume = bars["volume"].where(bars["volume"] > 0)
    log_volume = np.log(volume)
    trade_count = bars["trades"].where(bars["trades"] > 0)
    log_trades = np.log(trade_count)
    signed_volume = 2 * bars["taker_buy_volume"] - volume
    result = pd.DataFrame(index=bars.index)
    for lag in (1, 4, 24):
        result[f"ret_{lag}h"] = close.diff(lag)
    result["rv_24h"] = result["ret_1h"].rolling(24).std()
    result["bar_range"] = np.log(bars["high"] / bars["low"])
    result["volume_surprise"] = log_volume - log_volume.shift().rolling(24).median()
    result["trade_surprise"] = log_trades - log_trades.shift().rolling(24).median()
    result["taker_imbalance"] = signed_volume / volume
    result["taker_imbalance_6h"] = signed_volume.rolling(6).sum() / volume.rolling(6).sum()
    result["forward_return"] = bars["open"].shift(-3) / bars["open"].shift(-2) - 1
    result["exit_at"] = result.index + pd.Timedelta(hours=3)
    return result.loc[bars["open"].shift(-1).notna()].dropna()


def split(frame):
    train = frame.loc[frame["exit_at"] < VALIDATION_START]
    validation = frame.loc[(frame.index >= VALIDATION_START) & (frame["exit_at"] < TEST_START)]
    test = frame.loc[frame.index >= TEST_START]
    return train, validation, test


def score_market(target, panel, models):
    train, validation, test = panel[target]
    label = test["forward_return"].gt(0)
    columns = {"price": PRICE_ACTIVITY, "flow": PRICE_ACTIVITY + FLOW}
    runs = ("local",) if target == "BTCUSDT" else ("local", "btc_transfer")
    scores, trades, contrasts = [], [], []
    positions = {"buy_hold": pd.Series(True, index=test.index)}
    periods = [("all", test.index)]
    periods.extend((str(year), group.index) for year, group in test.groupby(test.index.year))
    base_probability = train["forward_return"].gt(0).mean()
    for period, index in periods:
        y = label.loc[index]
        scores.append({"market": target, "period": period, "model": "training_up_rate",
                       "hours": len(y), "brier": brier_score_loss(y, np.full(len(y), base_probability)),
                       "auc": 0.5})
    for run in runs:
        origin = "BTCUSDT" if run == "btc_transfer" else target
        errors = {}
        for variant, used in columns.items():
            model = models[origin, variant]
            probability = pd.Series(model.predict_proba(test[used])[:, 1], index=test.index)
            threshold = np.quantile(model.predict_proba(validation[used])[:, 1], 0.90)
            key = f"{run}_{variant}"
            positions[key] = probability.ge(threshold)
            errors[variant] = (probability - label.astype(float)) ** 2

            for period, index in periods:
                q = probability.loc[index]
                y = label.loc[index]
                scores.append({"market": target, "period": period, "model": key,
                               "hours": len(y), "brier": brier_score_loss(y, q),
                               "auc": roc_auc_score(y, q)})
        improvement = errors["price"] - errors["flow"]
        lo, hi = paired_interval(improvement)
        contrasts.append({"market": target, "training_market": origin, "hours": len(test),
                          "brier_improvement": improvement.mean(), "ci_low": lo, "ci_high": hi})
    for model, position in positions.items():
        for cost in COSTS:
            net, turnover = simulate(test["forward_return"], position, cost)
            stats = pnl_statistics(net, turnover, position)
            trades.append({"market": target, "model": model, "cost_bps_per_side": cost, **stats})
    return scores, trades, contrasts


def plot_ablation(contrasts, path):
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for i, row in enumerate(contrasts):
        same_market = row["market"] == row["training_market"]
        color = "#185a83" if same_market else "#997337"
        ax.hlines(i, row["ci_low"] * 10_000, row["ci_high"] * 10_000, color=color, lw=2)
        ax.scatter(row["brier_improvement"] * 10_000, i, color=color, zorder=3)
    ax.axvline(0, color="0.4", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(contrasts)),
                  [f"{r['training_market'][:-4]} training → {r['market'][:-4]} test"
                   for r in contrasts])
    ax.invert_yaxis()
    ax.set(title="Did taker flow lower Brier loss?", xlabel="Change in Brier loss (×10⁻⁴), positive favors flow")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/binance-transfer"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=REVIEWED_MANIFEST)
    args = parser.parse_args()
    bars, sources = load_inputs(args.data, args.manifest)
    panel = {market: split(feature_frame(frame)) for market, frame in bars.items()}
    with threadpool_limits(limits=2):
        models = {(market, name): fit_model(parts[0], columns)
                  for market, parts in panel.items()
                  for name, columns in (("price", PRICE_ACTIVITY), ("flow", PRICE_ACTIVITY + FLOW))}
        forecasts, execution, contrasts = [], [], []
        for market in MARKETS:
            by_model, by_cost, comparisons = score_market(market, panel, models)
            forecasts.extend(by_model)
            execution.extend(by_cost)
            contrasts.extend(comparisons)
    args.output.mkdir(parents=True, exist_ok=True)
    sources.to_csv(args.output / "sources.csv", index=False)
    for name, rows in [("forecasts", forecasts), ("execution", execution), ("flow_ablation", contrasts)]:
        pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False,
                                   float_format="%.8f")
    plot_ablation(contrasts, args.output / "flow_ablation.png")


if __name__ == "__main__":
    main()
