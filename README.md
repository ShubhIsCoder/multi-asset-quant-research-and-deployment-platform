# QuantLab

Point-in-time-correct multi-asset quant research and deployment platform.

    make up        # start stack
    make produce   # terminal 1: Binance trades -> Redpanda
    make bronze    # terminal 2: Redpanda -> Delta (MinIO)
    make test

UIs: Redpanda console :8080, MinIO :9001, MLflow :5000, Airflow :8082 (admin/admin), Spark :4040.
Design decisions live in docs/adr.
