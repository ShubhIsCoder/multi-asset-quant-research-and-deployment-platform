"""Purged-CV LightGBM baseline + sequential cost-aware backtest + shuffled-label control.

  python -m research.run_baseline --synthetic 0.0     # noise: should find nothing
  python -m research.run_baseline --synthetic 0.3     # planted signal: should find it
  python -m research.run_baseline                     # real exported bars
Every run is logged to MLflow (local ./mlruns by default); the experiment's run count is the
trial counter used to deflate the Sharpe ratio.
"""
import argparse
import json
import os

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # no git inside the container

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest.metrics import deflated_sharpe, summarize
from backtest.simple import round_trip_cost, sequential_trades
from features.bar_features import build_features
from features.cv import purged_kfold_indices
from features.labels import attach_times, average_uniqueness, bar_volatility, triple_barrier

LGB_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                  verbose=-1, random_state=0, n_jobs=2)


def prepare(bars: pd.DataFrame, horizon: int, pt: float, sl: float, vol_span: int):
    bars = bars.sort_values("bar_id").reset_index(drop=True)
    feats = build_features(bars)
    lab = attach_times(
        triple_barrier(bars["close"], bar_volatility(bars["close"], vol_span), horizon, pt, sl),
        bars)
    ok = feats.loc[lab.index].notna().all(axis=1)
    lab, X = lab[ok].reset_index(drop=True), feats.loc[lab.index][ok].reset_index(drop=True)
    w = average_uniqueness(lab["t0_pos"], lab["t1_pos"], len(bars))
    return bars, X, lab, w


def oof_proba(X, lab, w, n_splits, embargo):
    import lightgbm as lgb
    y = (lab["label"].to_numpy() == 1).astype(int)
    trained = lab["label"].to_numpy() != 0  # learn from barrier touches only
    p = np.full(len(X), np.nan)
    fold = np.full(len(X), -1)
    for f, (tr, te) in enumerate(
            purged_kfold_indices(lab["t0_pos"], lab["t1_pos"], n_splits, embargo)):
        tr = tr[trained[tr]]
        if len(tr) < 50 or len(np.unique(y[tr])) < 2:
            continue
        model = lgb.LGBMClassifier(**LGB_PARAMS).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        p[te] = model.predict_proba(X.iloc[te])[:, 1]
        fold[te] = f
    return p, y, trained, fold


def fold_auc(p, y, trained, fold) -> float:
    """Mean of per-fold AUCs. Pooling folds mixes each model's base-rate offset into the ranking."""
    from sklearn.metrics import roc_auc_score
    aucs = []
    for f in np.unique(fold[fold >= 0]):
        m = (fold == f) & trained & ~np.isnan(p)
        if m.sum() > 20 and len(np.unique(y[m])) > 1:
            aucs.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(aucs)) if aucs else np.nan


def evaluate(p, y, trained, fold, lab, min_conf, cost, years):
    auc = fold_auc(p, y, trained, fold)
    side = np.where(p > 0.5 + min_conf, 1, np.where(p < 0.5 - min_conf, -1, 0))
    side = np.where(np.isnan(p), 0, side)
    k, gross, net = sequential_trades(lab["t0_pos"], lab["t1_pos"], side, lab["ret"], cost)
    out = summarize(gross, net, years)
    out["auc"] = auc
    return out, net


def run(bars, args, name):
    bars, X, lab, w = prepare(bars, args.horizon, args.pt, args.sl, args.vol_span)
    years = max((bars["bar_end"].iloc[-1] - bars["bar_end"].iloc[0]).total_seconds(), 1) / 3.15e7
    cost = round_trip_cost(args.fee_bps, args.slippage_bps)
    p, y, trained, fold = oof_proba(X, lab, w, args.splits, args.horizon)
    real, net = evaluate(p, y, trained, fold, lab, args.min_conf, cost, years)

    # Null distribution: circularly shift (label, ret) by a random lag. This keeps their
    # autocorrelation and overlap structure but breaks alignment with the features. A plain
    # shuffle is too easy a null for time series (it understates the spread of chance results).
    nulls, n = [], len(lab)
    for j in range(args.n_null):
        rng = np.random.default_rng(args.seed * 1000 + j)
        shift = int(rng.integers(int(0.1 * n), int(0.9 * n)))
        lab_c = lab.copy()
        lab_c[["label", "ret"]] = np.roll(lab[["label", "ret"]].to_numpy(), shift, axis=0)
        pc, yc, tc, fc = oof_proba(X, lab_c, w, args.splits, args.horizon)
        nulls.append(evaluate(pc, yc, tc, fc, lab_c, args.min_conf, cost, years)[0])
    return real, nulls, net, n


def empirical_p(real_value, null_values) -> float:
    """P(null >= real), with the +1 correction so it is never exactly 0."""
    v = np.array([x for x in null_values if np.isfinite(x)])
    return float((1 + (v >= real_value).sum()) / (1 + len(v)))


def _clean(x):
    """JSON-safe: numpy scalars -> python, NaN/inf -> None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def log_mlflow(name, args, result, experiment):
    # Local dev uses the file store (no server needed on an 8 GB laptop). Newer MLflow wants an
    # explicit opt-in; point MLFLOW_TRACKING_URI at the MLflow server for the real setup.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    exp = mlflow.set_experiment(experiment)
    prior = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    n_trials = len(prior) + 1  # every run in this experiment is a trial we must pay for
    sr_var = None
    if "metrics.net_sharpe_trade" in prior and prior["metrics.net_sharpe_trade"].notna().sum() > 1:
        sr_var = float(prior["metrics.net_sharpe_trade"].dropna().var())
    dsr = deflated_sharpe(result["net_returns"], n_trials, sr_var)
    metrics = {k: v for k, v in result["metrics"].items() if v is not None}
    for k in ("p_auc", "p_gross", "null_auc_mean"):
        if result[k] is not None:
            metrics[k] = result[k]
    metrics["n_trials"] = n_trials
    metrics["deflated_sharpe"] = dsr if np.isfinite(dsr) else 0.0
    with mlflow.start_run(run_name=name):
        mlflow.log_params(dict(vars(args)))
        mlflow.log_metrics(metrics)
    return n_trials, float(dsr)


def main() -> None:
    # Files must stay writable for every container: Spark runs as root, Airflow as uid 50000
    # (both in group 0), and the repo is a shared bind mount. 002 => group-writable files.
    os.umask(0o002)
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=float, default=None, help="rho of synthetic AR(1) returns")
    ap.add_argument("--path", default="data/sample/dollar_bars.parquet")
    ap.add_argument("--symbols", nargs="*", help="only these symbols (default: all in the file)")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--pt", type=float, default=3.0)
    ap.add_argument("--sl", type=float, default=3.0)
    ap.add_argument("--vol-span", type=int, default=20)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--min-conf", type=float, default=0.03)
    ap.add_argument("--fee-bps", type=float, default=10.0)
    ap.add_argument("--slippage-bps", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-null", type=int, default=10, help="shifted-label null runs")
    ap.add_argument("--experiment", help="MLflow experiment name (default: baseline[-synthetic])")
    ap.add_argument("--out-json", help="write results as JSON; {symbol} is substituted")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    if args.synthetic is not None:
        from research.synth import make_bars
        frames = {f"SYN_rho{args.synthetic}": make_bars(args.n, args.synthetic, seed=args.seed)}
    else:
        allbars = pd.read_parquet(args.path)
        frames = {s: b for s, b in allbars.groupby("symbol")
                  if not args.symbols or s in args.symbols}
        if not frames:
            raise SystemExit(f"no bars for symbols {args.symbols} in {args.path}")
    experiment = args.experiment or ("baseline-synthetic" if args.synthetic is not None
                                     else "baseline")

    for name, bars in frames.items():
        real, nulls, net, n_lab = run(bars, args, name)
        auc_null = np.array([x["auc"] for x in nulls], dtype=float)
        gross_null = np.array([x["gross_mean"] for x in nulls], dtype=float)
        result = {
            "symbol": name, "n_bars": len(bars), "n_labels": n_lab, "metrics": dict(real),
            "p_auc": empirical_p(real["auc"], auc_null),
            "p_gross": empirical_p(real["gross_mean"], gross_null),
            "null_auc_mean": float(np.nanmean(auc_null)) if len(auc_null) else None,
            "null_auc_sd": float(np.nanstd(auc_null)) if len(auc_null) else None,
            "n_trials": 1, "deflated_sharpe": float(deflated_sharpe(net, 1)),
            "net_returns": net, "config": dict(vars(args)),
        }
        print(f"\n== {name}: {len(bars)} bars, {n_lab} labels ==")
        print(f"model  AUC={real['auc']:.3f} trades={real['n_trades']} hit={real['hit_rate']:.2f} "
              f"gross/trade={real['gross_mean']*1e4:+.1f}bp "
              f"net/trade={real['net_mean']*1e4:+.1f}bp "
              f"netSharpe/trade={real['net_sharpe_trade']:+.3f}")
        print(f"null   AUC={np.nanmean(auc_null):.3f}+-{np.nanstd(auc_null):.3f} "
              f"gross/trade={np.nanmean(gross_null)*1e4:+.1f}+-{np.nanstd(gross_null)*1e4:.1f}bp "
              f"({len(nulls)} shifted-label runs)")
        print(f"empirical p: AUC={result['p_auc']:.3f} gross={result['p_gross']:.3f} "
              "(small = unlikely by chance)")
        if not args.no_mlflow:
            result["n_trials"], result["deflated_sharpe"] = log_mlflow(name, args, result,
                                                                      experiment)
            print(f"MLflow trials so far: {result['n_trials']} | "
                  f"Deflated Sharpe (P[SR>0]): {result['deflated_sharpe']:.3f}")
        if args.out_json:
            path = args.out_json.format(symbol=name)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            result["net_returns"] = [float(x) for x in net]
            with open(path, "w") as f:
                json.dump(_clean(result), f)


if __name__ == "__main__":
    main()