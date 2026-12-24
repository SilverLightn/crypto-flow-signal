"""Minute-snapshot order-book directional benchmark (educational research only)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

REVISION = "1c816168ac67f2c3655a2a9383227cdbcff32c6b"
SOURCE = f"https://huggingface.co/datasets/XinranSong/nanojev-coinbase-btc-direction-v2/resolve/{REVISION}/trading/raw/BTC_1min.csv.zip"
SHA256 = "8a6035dcdd26b4bdf3e861bfbf430a0a37f8939cc3914b8e1e27d0b40599e5b8"
LOOKBACK, DELAY, HORIZON, FLAT_BPS = 12, 2, 5, 2.0
CLASSES = np.array([0, 1, 2])  # down, flat, up
FEATURES = ["return_bps", "spread_bps", "imbalance_1", "imbalance_5", "imbalance_10",
            "log_depth_5", "depth_width_5_bps", "depth_width_10_bps"]
SPLITS = [("train", "2021-04-07", "2021-04-14"),
          ("validation", "2021-04-14", "2021-04-16"),
          ("test", "2021-04-16", "2021-04-20")]
NOTIONAL_COLS = [f"{side}_notional_{i}" for side in ("bids", "asks") for i in range(10)]
DISTANCE_COLS = [f"{side}_distance_{i}" for side in ("bids", "asks") for i in (4, 9)]
COLS = ["system_time", "midpoint", "spread", *NOTIONAL_COLS, *DISTANCE_COLS]


def load_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("Unexpected archive checksum")
        path.write_bytes(payload)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected archive checksum")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open("BTC_1min.csv") as f:
            return pd.read_csv(f, usecols=COLS)


def features(frame):
    t = pd.to_datetime(frame["system_time"], utc=True, format="mixed")
    minute = t.dt.floor("min").astype("int64").to_numpy() // (60 * 10**9)
    timestamp = t.astype("int64").to_numpy()  # actual observation timing
    if np.any(np.diff(minute) <= 0):
        raise ValueError("Duplicate or unordered minute")
    p, spread = (frame[c].to_numpy(dtype=float) for c in ("midpoint", "spread"))
    bids = frame[[f"bids_notional_{i}" for i in range(10)]].to_numpy(dtype=float)
    asks = frame[[f"asks_notional_{i}" for i in range(10)]].to_numpy(dtype=float)
    if np.any(p <= 0) or np.any(spread < 0) or np.any(spread >= 2*p):
        raise ValueError("Invalid bid/ask proxy")
    if np.any(bids < 0) or np.any(asks < 0):
        raise ValueError("Negative book depth")
    def imbalance(k):
        b, a = bids[:, :k].sum(1), asks[:, :k].sum(1)
        return (b-a)/np.maximum(b+a, 1e-12)
    def width(level):
        return 1e4 * (frame[f"asks_distance_{level}"].to_numpy()
                      - frame[f"bids_distance_{level}"].to_numpy())
    returns = np.r_[np.nan, 1e4*np.diff(np.log(p))]
    x = np.column_stack((returns, 1e4*spread/p, imbalance(1), imbalance(5),
                         imbalance(10), np.log1p((bids[:, :5]+asks[:, :5]).sum(1)),
                         width(4), width(9)))
    return x, minute, timestamp, p, spread


def build_samples(frame, start, stop, lookback=LOOKBACK, delay=DELAY, horizon=HORIZON):
    """Only contiguous minute windows completely inside a time partition.

    A sample's feature anchor is i, first available execution proxy i+delay,
    and target exit i+delay+horizon. The previous row is included in the
    gap/boundary test because each return feature uses that row.
    """
    if lookback < 1 or delay < 2 or horizon < 1:
        raise ValueError("Require lookback>=1, delay>=2, horizon>=1")
    x, minute, timestamp, p, spread = features(frame)
    first, last = (pd.Timestamp(v, tz="UTC").value//(60*10**9) for v in (start, stop))
    idx = np.arange(lookback, len(frame)-delay-horizon)
    prev, entry, end = idx-lookback, idx+delay, idx+delay+horizon
    keep = ((minute[end]-minute[prev] == lookback+delay+horizon)
            & (minute[prev] >= first) & (minute[end] < last)
            & (timestamp[entry]-timestamp[idx] >= 60*10**9))
    idx, prev, entry, end = (arr[keep] for arr in (idx, prev, entry, end))
    windows = x[idx[:, None] - np.arange(lookback-1, -1, -1)]
    if not np.all(np.isfinite(windows)):
        raise ValueError("Non-finite model features")
    r = 1e4*(p[end]/p[entry]-1)
    labels = np.where(r < -FLAT_BPS, 0, np.where(r > FLAT_BPS, 2, 1))
    # Crossing observed top-of-book proxies, before configurable costs.
    gross_quote_bps = 1e4*((p[end]-spread[end]/2)/(p[entry]+spread[entry]/2)-1)
    return dict(x=windows, y=labels, decision_minute=minute[idx], entry_minute=minute[entry],
                exit_minute=minute[end], first_minute=minute[prev], mid_return_bps=r,
                gross_quote_bps=gross_quote_bps)


class Scaler:
    def fit(self, x):
        self.mean = x.mean(axis=(0, 1))
        self.std = np.maximum(x.std(axis=(0, 1)), 1e-8)
        return self

    def transform(self, x):
        return np.clip((x-self.mean)/self.std, -10., 10.)


class TemporalCNN:
    """Small shared temporal convolution, ReLU, dense ReLU, softmax.

    Shared 3-step filters make this a sequence model, not an MLP on static
    features. A deliberately tiny NumPy implementation keeps it CPU-only
    and allows finite-difference testing of the analytic gradients.
    """
    def __init__(self, length, dim, seed, filters=12, hidden=24, kernel=3):
        self.rng = np.random.default_rng(seed)
        self.kernel = kernel
        flattened = (length-kernel+1)*filters
        self.params = {
            "conv": self.rng.normal(0, np.sqrt(2/(kernel*dim)), (kernel, dim, filters)),
            "conv_b": np.zeros(filters),
            "dense": self.rng.normal(0, np.sqrt(2/flattened), (flattened, hidden)),
            "dense_b": np.zeros(hidden),
            "out": self.rng.normal(0, np.sqrt(2/hidden), (hidden, 3)),
            "out_b": np.zeros(3),
        }

    def forward(self, x):
        w = np.lib.stride_tricks.sliding_window_view(x, self.kernel, axis=1).transpose(0, 1, 3, 2)
        p = self.params
        c = np.einsum("btki,kic->btc", w, p["conv"], optimize=True) + p["conv_b"]
        flat = np.maximum(c, 0).reshape(len(x), -1)
        h = flat@p["dense"] + p["dense_b"]
        relu = np.maximum(h, 0)
        z = relu@p["out"] + p["out_b"]
        probs = np.exp(z-z.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return probs, (w, c, flat, h, relu)

    def loss_grad(self, x, y):
        p = self.params
        probs, (w, c, flat, h, relu) = self.forward(x)
        n = len(y)
        loss = -np.log(np.clip(probs[np.arange(n), y], 1e-15, 1)).mean()
        dz = probs.copy()
        dz[np.arange(n), y] -= 1
        dz /= n
        dh = (dz@p["out"].T)*(h > 0)
        dc = (dh@p["dense"].T).reshape(c.shape)*(c > 0)
        g = {"out": relu.T@dz, "out_b": dz.sum(0), "dense": flat.T@dh,
             "dense_b": dh.sum(0), "conv": np.einsum("btki,btc->kic", w, dc, optimize=True),
             "conv_b": dc.sum((0, 1))}
        return loss, g

    def predict_proba(self, x):
        return np.concatenate([self.forward(x[i:i+1024])[0] for i in range(0, len(x), 1024)])

    def fit(self, x, y, xv, yv, epochs=35, batch_size=256, patience=6):
        m, v = ({k: np.zeros_like(w) for k, w in self.params.items()} for _ in range(2))
        step, best_loss, best, best_epoch, records = 0, float("inf"), None, None, []
        for epoch in range(epochs):
            indices = self.rng.permutation(len(y))
            losses = []
            for start in range(0, len(y), batch_size):
                batch = indices[start:start+batch_size]
                loss, grad = self.loss_grad(x[batch], y[batch])
                losses.append(loss)
                step += 1
                for key in self.params:
                    m[key] = .9*m[key]+.1*grad[key]
                    v[key] = .999*v[key]+.001*grad[key]**2
                    self.params[key] -= .001*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
            val_loss = log_loss(yv, self.predict_proba(xv), labels=CLASSES)
            records.append(dict(epoch=epoch+1, train_loss=float(np.mean(losses)), validation_loss=float(val_loss)))
            if val_loss < best_loss - 1e-5:
                best = {k: v.copy() for k, v in self.params.items()}
                best_loss, best_epoch = val_loss, epoch+1
            if epoch+1-best_epoch >= patience:
                break
        self.params = best
        return dict(best_epoch=best_epoch, validation_log_loss=float(best_loss), history=records)


def score(y, p):
    pred = p.argmax(axis=1)
    truth = np.eye(3)[y]
    metrics = dict(n=len(y), accuracy=accuracy_score(y, pred),
                   balanced_accuracy=balanced_accuracy_score(y, pred),
                   macro_f1=f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
                   log_loss=log_loss(y, p, labels=CLASSES),
                   brier_multiclass=np.mean(((p-truth)**2).sum(axis=1)))
    if len(set(y)) == 3:
        metrics["macro_ovr_auc"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=CLASSES)
    return {k: float(v) if k != "n" else int(v) for k, v in metrics.items()}


def paired_block_logloss(sample, candidate, baseline, repeats=1000):
    """Approximate paired UTC-hour-block bootstrap, not independent days."""
    y = sample["y"]
    index = np.arange(len(y))
    delta = -np.log(np.clip(candidate[index, y], 1e-15, 1)) + np.log(np.clip(baseline[index, y], 1e-15, 1))
    blocks = sample["decision_minute"]//60
    labels = np.unique(blocks)
    sums = np.array([delta[blocks == b].sum() for b in labels])
    counts = np.array([(blocks == b).sum() for b in labels])
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, len(labels), size=(repeats, len(labels)))
    means = sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return dict(blocks=len(labels), repeats=repeats, mean_difference=float(delta.mean()),
                percentile_95=[float(v) for v in np.quantile(means, [.025, .975])])


def quote_diagnostic(sample, p):
    """Illustrative long-only quote-crossing P&L, not executed or certified."""
    # Stride seven minutes ensures no overlap independent of dropped windows.
    selected = (sample["decision_minute"] % (DELAY+HORIZON) == 0) & (p[:, 2]-p[:, 0] > .10)
    r = sample["gross_quote_bps"][selected]
    assert np.all(sample["entry_minute"][selected][1:] >= sample["exit_minute"][selected][:-1])
    return {"nonoverlap_opportunities": int((sample["decision_minute"] % (DELAY+HORIZON) == 0).sum()),
            "long_signals": int(len(r)),
            "quote_crossing_mean_bps": float(r.mean()) if len(r) else None,
            "net_mean_bps_per_roundtrip": {str(cost): float((r-2*cost).mean()) if len(r) else None
                                           for cost in (1, 5, 10)}}


def run(frame, out):
    out.mkdir(parents=True, exist_ok=True)
    data = {n: build_samples(frame, start, stop) for n, start, stop in SPLITS}
    train, val, test = (data[n] for n in ("train", "validation", "test"))
    for left, right in ((train, val), (val, test)):
        assert left["exit_minute"].max() < right["first_minute"].min()
    scaler = Scaler().fit(train["x"])
    X, Xv, Xt = (scaler.transform(d["x"]) for d in (train, val, test))
    y, yv, yt = (d["y"] for d in (train, val, test))
    probs = {"prior": (np.tile(np.bincount(y, minlength=3)/len(y), (len(yv), 1)),
                       np.tile(np.bincount(y, minlength=3)/len(y), (len(yt), 1)))}
    for model_name, model, z, zv, zt in (
        ("logistic_snapshot", LogisticRegression(C=1., max_iter=500), X[:, -1], Xv[:, -1], Xt[:, -1]),
        ("logistic_sequence", LogisticRegression(C=1., max_iter=500), X.reshape(len(y), -1),
         Xv.reshape(len(yv), -1), Xt.reshape(len(yt), -1)),
        ("hist_gradient_boost", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
         min_samples_leaf=40, l2_regularization=1., early_stopping=False, random_state=23),
         X.reshape(len(y), -1), Xv.reshape(len(yv), -1), Xt.reshape(len(yt), -1)),
    ):
        model.fit(z, y)
        assert np.array_equal(model.classes_, CLASSES)
        probs[model_name] = model.predict_proba(zv), model.predict_proba(zt)
    histories, seed_predictions = {}, []
    for seed in (17, 23, 42):
        model = TemporalCNN(X.shape[1], X.shape[2], seed)
        histories[str(seed)] = model.fit(X, y, Xv, yv)
        seed_predictions.append((model.predict_proba(Xv), model.predict_proba(Xt)))
    probs["temporal_cnn"] = tuple(np.mean([p[i] for p in seed_predictions], axis=0) for i in (0, 1))
    metrics = {"source_rows": len(frame), "source_sha256": SHA256, "feature_names": FEATURES,
               "lookback": LOOKBACK, "delay": DELAY, "horizon": HORIZON, "flat_bps": FLAT_BPS,
               "split": {name: {"n": len(d["y"]), "down_flat_up": np.bincount(d["y"], minlength=3).tolist(),
                                "first_feature_minute": int(d["first_minute"].min()),
                                "last_exit_minute": int(d["exit_minute"].max())} for name, d in data.items()},
               "models": {}, "seed_training": histories}
    days = pd.to_datetime(test["decision_minute"]*60, unit="s", utc=True).strftime("%Y-%m-%d")
    day_rows, cal_rows = [], []
    for name, (pv, pt) in probs.items():
        metrics["models"][name] = {"validation": score(yv, pv), "test": score(yt, pt),
                                    "quote_diagnostic": quote_diagnostic(test, pt)}
        for day in sorted(set(days)):
            mask = days == day
            day_rows.append({"model": name, "date": day, **score(yt[mask], pt[mask])})
        for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
            mask = (pt[:, 2] >= lo) & ((pt[:, 2] < hi) if hi < 1 else (pt[:, 2] <= hi))
            if mask.any():
                cal_rows.append({"model": name, "low": lo, "high": hi, "n": int(mask.sum()),
                                 "mean_pred_up": pt[mask, 2].mean(), "observed_up": (yt[mask] == 2).mean()})
    metrics["paired_hour_bootstrap_vs_snapshot_logistic"] = {name: paired_block_logloss(test, pt, probs["logistic_snapshot"][1]) for name, (_, pt) in probs.items() if name != "logistic_snapshot"}
    metrics["cnn_seed_test_scores"] = {str(seed): score(yt, pt) for seed, (_, pt) in zip((17, 23, 42), seed_predictions)}
    pd.DataFrame(day_rows).to_csv(out/"day_metrics.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out/"up_calibration.csv", index=False)
    (out/"metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    for name, m in metrics["models"].items():
        print(name, "val log_loss", round(m["validation"]["log_loss"], 5),
              "test log_loss", round(m["test"]["log_loss"], 5),
              "test F1", round(m["test"]["macro_f1"], 5), m["quote_diagnostic"])
    print(metrics["split"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/BTC_1min.csv.zip"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(load_data(args.data), args.out)

