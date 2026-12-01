"""Research pipeline: history -> data gate -> evaluate each symbol -> promotion gate.

Trigger manually (schedule=None). Parameters `start` / `end` = history window (the first `warmup`
days only collect volume). Previously downloaded days are reused.
Airflow only orchestrates: all logic lives in tested modules.
Runs one task at a time (max_active_tasks=1) because the target laptop has 8 GB of RAM.
"""
import json
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

REPO = os.environ.get("QUANTLAB_REPO", "/opt/airflow/repo")
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
ENV = {"PYTHONPATH": REPO, "MLFLOW_ALLOW_FILE_STORE": "true",
       "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI", f"file:{REPO}/mlruns")}
RUN_DIR = "data/runs/{{ ts_nodash }}"  # ts_nodash: no ':' so it is a valid Windows folder name


def _bash(cmd: str) -> str:
    return f"cd {REPO} && {cmd}"


def data_gate(**_):
    from research.data_gate import check_history
    problems = check_history(f"{REPO}/data/history", SYMBOLS)
    if problems:
        raise AirflowFailException("data gate failed:\n- " + "\n- ".join(problems))
    print("data gate passed")


def promotion_gate(ts_nodash, **_):
    from research.promotion import decide, format_decision
    results = []
    for s in SYMBOLS:
        with open(f"{REPO}/data/runs/{ts_nodash}/eval_{s}.json") as f:
            results.append(json.load(f))
    decision = decide(results)
    text = format_decision(decision)
    print(text)
    out = f"{REPO}/data/runs/{ts_nodash}"
    with open(f"{out}/decision.json", "w") as f:
        json.dump(decision, f, indent=1)
    with open(f"{out}/decision.txt", "w") as f:
        f.write(text)
    return "promote" if decision["promote"] else "reject"


def promote(ts_nodash, **_):
    # Registry integration (MLflow model registry on the server) plugs in here.
    with open(f"{REPO}/data/champion.json", "w") as f:
        json.dump({"run": ts_nodash, "promoted_at": datetime.utcnow().isoformat()}, f)


def reject(ts_nodash, **_):
    print(f"No model promoted for run {ts_nodash}; see data/runs/{ts_nodash}/decision.txt")


with DAG(
    dag_id="research_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    params={
        "start": Param("2025-09-26", type="string", description="first history day (YYYY-MM-DD)"),
        # explicit on purpose: a moving 'today' silently triggers a huge download
        "end": Param("2025-11-25", type="string", description="last history day (YYYY-MM-DD)"),
    },
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["research"],
) as dag:
    download = BashOperator(
        task_id="download_bars", env=ENV, append_env=True,
        bash_command=_bash("python -m ingestion.binance_history --symbols " + " ".join(SYMBOLS)
                           + " --start {{ params.start }} --end {{ params.end }}"),
    )
    gate = PythonOperator(task_id="data_gate", python_callable=data_gate)
    evaluations = [
        BashOperator(
            task_id=f"evaluate_{s}", env=ENV, append_env=True, retries=0,
            bash_command=_bash(
                "python -m research.run_baseline --path data/history/dollar_bars.parquet"
                f" --symbols {s} --out-json {RUN_DIR}/eval_{s}.json"),
        )
        for s in SYMBOLS
    ]
    decide_task = BranchPythonOperator(task_id="promotion_gate", python_callable=promotion_gate)
    promote_task = PythonOperator(task_id="promote", python_callable=promote)
    reject_task = PythonOperator(task_id="reject", python_callable=reject)

    download >> gate
    prev = gate
    for ev in evaluations:  # sequential on purpose (RAM)
        prev >> ev
        prev = ev
    prev >> decide_task >> [promote_task, reject_task]