"""Promotion gate: a model may only become champion if EVERY check passes.

The gate is deliberately conservative and is applied to numbers produced by purged CV, the
shifted-label null and the deflated Sharpe, never to in-sample or single-split results.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Gates:
    min_trades: int = 300             # enough independent trades for the stats to mean anything
    max_p_auc: float = 0.05           # AUC must beat the shifted-label null
    max_p_gross: float = 0.05         # gross edge per trade must beat the null
    min_net_mean_bp: float = 0.0      # AFTER costs, average trade must be positive
    min_deflated_sharpe: float = 0.95  # P(true Sharpe > 0) after paying for every trial
    max_drawdown: float = 0.30        # cumulative log-return peak-to-trough
    null_auc_band: tuple = (0.45, 0.55)  # sanity: the control itself must look like chance


def _num(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def evaluate_gates(result: dict, g: Gates = Gates()) -> dict:
    """result: one entry of run_baseline's --out-json. Returns {passed, checks[]}."""
    m = result.get("metrics", {})
    lo, hi = g.null_auc_band
    specs = [
        ("enough_trades", _num(m.get("n_trades")), lambda v: v >= g.min_trades,
         f">= {g.min_trades}"),
        ("auc_beats_null", _num(result.get("p_auc")), lambda v: v <= g.max_p_auc,
         f"p <= {g.max_p_auc}"),
        ("gross_edge_beats_null", _num(result.get("p_gross")), lambda v: v <= g.max_p_gross,
         f"p <= {g.max_p_gross}"),
        ("net_edge_positive_bp", None if _num(m.get("net_mean")) is None else m["net_mean"] * 1e4,
         lambda v: v > g.min_net_mean_bp, f"> {g.min_net_mean_bp}"),
        ("deflated_sharpe", _num(result.get("deflated_sharpe")),
         lambda v: v >= g.min_deflated_sharpe, f">= {g.min_deflated_sharpe}"),
        ("drawdown_ok", _num(m.get("max_drawdown")), lambda v: v <= g.max_drawdown,
         f"<= {g.max_drawdown}"),
        ("null_control_sane", _num(result.get("null_auc_mean")), lambda v: lo <= v <= hi,
         f"in [{lo}, {hi}]"),
    ]
    checks = []
    for name, value, ok, needed in specs:
        passed = value is not None and bool(ok(value))  # missing/NaN never passes
        checks.append({"check": name, "value": value, "required": needed, "passed": passed})
    return {"symbol": result.get("symbol"), "passed": all(c["passed"] for c in checks),
            "checks": checks}


def decide(results: list[dict], g: Gates = Gates()) -> dict:
    """Promote only if at least one symbol passes every gate; report all reasons either way."""
    evaluations = [evaluate_gates(r, g) for r in results]
    winners = [e["symbol"] for e in evaluations if e["passed"]]
    return {"promote": bool(winners), "winners": winners, "evaluations": evaluations}


def format_decision(decision: dict) -> str:
    lines = [f"PROMOTE: {decision['promote']}  winners={decision['winners']}"]
    for e in decision["evaluations"]:
        lines.append(f"- {e['symbol']}: {'PASS' if e['passed'] else 'REJECT'}")
        for c in e["checks"]:
            v = "n/a" if c["value"] is None else f"{c['value']:.4g}"
            mark = "ok" if c["passed"] else "XX"
            lines.append(f"    [{mark}] {c['check']} = {v} (need {c['required']})")
    return "\n".join(lines)