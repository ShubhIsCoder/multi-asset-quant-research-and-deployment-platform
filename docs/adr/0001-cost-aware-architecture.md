# ADR 0001: Cost-aware architecture

Status: accepted. Budget: ~USD 100 total.

Decision: develop against a local Docker stack (Redpanda, Spark local mode, MinIO, Airflow,
MLflow) using the same code that runs in the cloud; use cloud only for object storage, one small
always-on VM, and short serverless Spark bursts. Managed Kafka, MWAA/Composer and NAT gateways
are excluded.

Consequences: S3-compatible APIs everywhere (s3a://), no cloud-specific code in jobs,
Terraform covers only the cloud footprint, teardown script is mandatory.
