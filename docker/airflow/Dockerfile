FROM apache/airflow:2.9.3-python3.11
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
USER airflow
# pandas/numpy already ship with Airflow; add only what the research code needs
RUN pip install --no-cache-dir boto3 mlflow-skinny pyarrow lightgbm scikit-learn