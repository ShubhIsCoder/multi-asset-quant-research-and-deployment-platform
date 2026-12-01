import json

import numpy as np
import pandas as pd

from research.data_gate import check_history
from research.promotion import Gates, decide, evaluate_gates, format_decision


def _good():
    return {"symbol": "X", "p_auc": 0.01, "p_gross": 0.02, "null_auc_mean": 0.50,
            "deflated_sharpe": 0.97,
            "metrics": {"n_trades": 500, "net_mean": 0.0015, "max_drawdown": 0.1}}


def test_clean_result_is_promoted():
    d = decide([_good()])
    assert d["promote"] and d["winners"] == ["X"]


def test_each_gate_can_block_promotion():
    breaks = {
        "enough_trades": lambda r: r["metrics"].update(n_trades=50),
        "auc_beats_null": lambda r: r.update(p_auc=0.3),
        "gross_edge_beats_null": lambda r: r.update(p_gross=0.3),
        "net_edge_positive_bp": lambda r: r["metrics"].update(net_mean=-0.0024),
        "deflated_sharpe": lambda r: r.update(deflated_sharpe=0.4),
        "drawdown_ok": lambda r: r["metrics"].update(max_drawdown=0.9),
        "null_control_sane": lambda r: r.update(null_auc_mean=0.7),
    }
    for name, mutate in breaks.items():
        r = _good()
        mutate(r)
        ev = evaluate_gates(r)
        failed = [c["check"] for c in ev["checks"] if not c["passed"]]
        assert failed == [name], (name, failed)
        assert not ev["passed"]


def test_missing_or_nan_values_never_pass():
    r = _good()
    r["deflated_sharpe"] = float("nan")
    del r["metrics"]["max_drawdown"]
    failed = {c["check"] for c in evaluate_gates(r)["checks"] if not c["passed"]}
    assert failed == {"deflated_sharpe", "drawdown_ok"}


def test_real_baseline_results_from_the_first_run_are_rejected():
    btc = {"symbol": "BTCUSDT", "p_auc": 0.273, "p_gross": 0.545, "null_auc_mean": 0.496,
           "deflated_sharpe": 0.0,
           "metrics": {"n_trades": 782, "net_mean": -0.00245, "max_drawdown": 1.9}}
    eth = {"symbol": "ETHUSDT", "p_auc": 1.0, "p_gross": 0.545, "null_auc_mean": 0.504,
           "deflated_sharpe": 0.0,
           "metrics": {"n_trades": 740, "net_mean": -0.00233, "max_drawdown": 1.8}}
    d = decide([btc, eth])
    assert not d["promote"]
    assert "REJECT" in format_decision(d)


def test_stricter_gates_are_configurable():
    assert not evaluate_gates(_good(), Gates(min_trades=1000))["passed"]


def _history(tmp_path, **manifest_overrides):
    t = pd.date_range("2025-01-01", periods=1200, freq="min")
    bars = pd.DataFrame({"symbol": "X", "bar_id": range(1200), "open": 1.0, "close": 1.0,
                         "high": 1.1, "low": 0.9, "bar_start": t, "bar_end": t,
                         "known_time": t + pd.Timedelta(seconds=1)})
    bars.to_parquet(tmp_path / "dollar_bars.parquet")
    day = {"status": "ok", "rows": 1_000_000, "bad_rows": 0, "missing_ids": 0,
           "ids_monotonic": True, **manifest_overrides}
    (tmp_path / "manifest_X.json").write_text(json.dumps({"2025-01-01": day}))
    return tmp_path


def test_data_gate_passes_clean_history(tmp_path):
    assert check_history(_history(tmp_path), ["X"], min_bars=1000) == []


def test_data_gate_catches_problems(tmp_path):
    assert any("missing trade ids" in p for p in
               check_history(_history(tmp_path, missing_ids=5000), ["X"]))
    assert any("not monotonic" in p for p in
               check_history(_history(tmp_path, ids_monotonic=False), ["X"]))
    assert any("only" in p for p in check_history(_history(tmp_path), ["X"], min_bars=5000))
    assert any("does not exist" in p for p in check_history(tmp_path / "nowhere", ["X"]))


def test_drawdown_metric():
    from backtest.metrics import summarize
    net = np.array([0.02, -0.03, -0.01, 0.05])
    assert abs(summarize(net, net, 1.0)["max_drawdown"] - 0.04) < 1e-12