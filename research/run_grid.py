"""Pre-registered experiment grid v1 (see docs/preregistration.md). Run it ONCE.

Every cell is a trial: the Deflated Sharpe is computed with N = number of cells, using the
variance of Sharpe ratios across all of them. Nothing is dropped from the report, and the script
refuses to overwrite earlier results unless told to (which breaks the pre-registration).
"""
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.metrics import deflated_sharpe, per_trade_sharpe
from backtest.simple import round_trip_cost
from research.promotion import Gates, evaluate_gates
from research.run_baseline import LGB_PARAMS, _clean, empirical_p, evaluate, oof_proba, prepare

HORIZONS = (10, 20, 40)      # bars until the vertical barrier
WIDTHS = (2.0, 3.0, 4.0)     # barrier = width * per-bar volatility, symmetric
COSTS = {                    # (fee_bps, slippage_bps) per side
    "primary": (10.0, 2.0),                 # retail taker; used for ALL decisions
    "low_cost_sensitivity": (2.0, 1.0),     # maker/VIP-like; reported only, never used to select
}
FIXED = {"vol_span": 20, "splits": 5, "min_conf": 0.03, "n_null": 20, "seed": 0}


def spec(horizons=HORIZONS, widths=WIDTHS, fixed=None) -> dict:
    return {"horizons": list(horizons), "widths": list(widths),
            "costs_bps_per_side": {k: list(v) for k, v in COSTS.items()},
            "fixed": dict(fixed or FIXED), "lightgbm": LGB_PARAMS, "gates": asdict(Gates())}


def spec_hash(**kw) -> str:
    blob = json.dumps(spec(**kw), sort_keys=True, default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def run_cell(bars: pd.DataFrame, horizon: int, width: float, fixed: dict) -> dict:
    bars, X, lab, w = prepare(bars, horizon, width, width, fixed["vol_span"])
    years = max((bars["bar_end"].iloc[-1] - bars["bar_end"].iloc[0]).total_seconds(), 1) / 3.15e7
    p, y, trained, fold = oof_proba(X, lab, w, fixed["splits"], horizon)  # embargo = horizon
    cell = {"horizon": horizon, "width": width, "n_labels": len(lab)}
    for name, (fee, slip) in COSTS.items():
        m, net = evaluate(p, y, trained, fold, lab, fixed["min_conf"],
                          round_trip_cost(fee, slip), years)
        cell[name] = {"metrics": m, "net_returns": [float(x) for x in net]}

    nulls, n = [], len(lab)  # circularly shifted labels: keeps autocorrelation, breaks alignment
    for j in range(fixed["n_null"]):
        rng = np.random.default_rng(fixed["seed"] * 1000 + j)
        shift = int(rng.integers(int(0.1 * n), int(0.9 * n)))
        lab_c = lab.copy()
        lab_c[["label", "ret"]] = np.roll(lab[["label", "ret"]].to_numpy(), shift, axis=0)
        pc, yc, tc, fc = oof_proba(X, lab_c, w, fixed["splits"], horizon)
        nulls.append(evaluate(pc, yc, tc, fc, lab_c, fixed["min_conf"],
                              round_trip_cost(*COSTS["primary"]), years)[0])
    real = cell["primary"]["metrics"]
    cell["p_auc"] = empirical_p(real["auc"], [x["auc"] for x in nulls])
    cell["p_gross"] = empirical_p(real["gross_mean"], [x["gross_mean"] for x in nulls])
    cell["null_auc_mean"] = float(np.nanmean([x["auc"] for x in nulls]))
    return cell


def run_grid(frames: dict, out_dir, horizons=HORIZONS, widths=WIDTHS, fixed=None,
             allow_rerun=False, log=print) -> dict:
    fixed = dict(fixed or FIXED)
    out = Path(out_dir)
    if (out / "results.json").exists() and not allow_rerun:
        raise SystemExit(f"{out}/results.json exists. A pre-registered grid is run once; "
                         "use --allow-rerun only for a clearly labelled new version.")
    cells = []
    for sym, bars in frames.items():
        for h, wd in product(horizons, widths):
            c = run_cell(bars, h, wd, fixed)
            c["symbol"] = sym
            cells.append(c)
            m = c["primary"]["metrics"]
            log(f"{sym} h={h} w={wd}: trades={m['n_trades']} AUC={m['auc']:.3f} "
                f"gross={m['gross_mean']*1e4:+.1f}bp net={m['net_mean']*1e4:+.1f}bp "
                f"p_gross={c['p_gross']:.3f}")

    n_trials = len(cells)
    sharpes = np.array([per_trade_sharpe(c["primary"]["net_returns"]) for c in cells], float)
    sr_var = float(np.nanvar(sharpes, ddof=1)) if np.isfinite(sharpes).sum() > 1 else None
    for c in cells:
        c["deflated_sharpe"] = deflated_sharpe(c["primary"]["net_returns"], n_trials, sr_var)
        c["gate"] = evaluate_gates({
            "symbol": f"{c['symbol']} h={c['horizon']} w={c['width']}",
            "p_auc": c["p_auc"], "p_gross": c["p_gross"], "null_auc_mean": c["null_auc_mean"],
            "deflated_sharpe": c["deflated_sharpe"], "metrics": c["primary"]["metrics"]})
        c["low_cost_net_bp"] = c["low_cost_sensitivity"]["metrics"]["net_mean"] * 1e4
        for k in COSTS:
            del c[k]["net_returns"]
    result = {"spec_hash": spec_hash(horizons=horizons, widths=widths, fixed=fixed),
              "n_trials": n_trials, "sr_var_across_trials": sr_var,
              "passing_cells": [f"{c['symbol']} h={c['horizon']} w={c['width']}"
                                for c in cells if c["gate"]["passed"]],
              "cells": cells}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(_clean(result), indent=1))
    (out / "results.md").write_text(markdown(result))
    return result


def markdown(r: dict) -> str:
    rows = ["| symbol | horizon | width | trades | AUC | gross bp | net bp | p_gross | DSR | "
            "net bp @ low cost | gates |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["cells"]:
        m = c["primary"]["metrics"]
        failed = [k["check"] for k in c["gate"]["checks"] if not k["passed"]]
        rows.append(f"| {c['symbol']} | {c['horizon']} | {c['width']:g} | {m['n_trades']} | "
                    f"{m['auc']:.3f} | {m['gross_mean']*1e4:+.1f} | {m['net_mean']*1e4:+.1f} | "
                    f"{c['p_gross']:.3f} | {c['deflated_sharpe']:.3f} | "
                    f"{c['low_cost_net_bp']:+.1f} | "
                    f"{'PASS' if c['gate']['passed'] else 'fail: ' + ', '.join(failed)} |")
    head = (f"# Grid results (spec {r['spec_hash']}, {r['n_trials']} trials)\n\n"
            f"Cells passing every gate: {r['passing_cells'] or 'none'}\n\n")
    return head + "\n".join(rows) + "\n"


def main() -> None:
    os.umask(0o002)  # shared bind mount: keep files writable for every container
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/history/dollar_bars.parquet")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--out", default="data/runs/grid-prereg-v1")
    ap.add_argument("--allow-rerun", action="store_true")
    ap.add_argument("--print-spec-hash", action="store_true")
    a = ap.parse_args()
    if a.print_spec_hash:
        print(spec_hash())
        return
    bars = pd.read_parquet(a.path)
    frames = {s: b for s, b in bars.groupby("symbol") if not a.symbols or s in a.symbols}
    r = run_grid(frames, a.out, allow_rerun=a.allow_rerun)
    print(f"\nspec {r['spec_hash']} | trials {r['n_trials']} | "
          f"passing: {r['passing_cells'] or 'none'}")
    print(f"details: {a.out}/results.md")


if __name__ == "__main__":
    main()