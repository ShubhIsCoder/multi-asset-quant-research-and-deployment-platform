# ADR 0002: S3-compatible store for local development

Status: accepted.

Context: MinIO withdrew its community images from Docker Hub and Quay in 2025-26. Our jobs use
only the S3 API (s3a://), so the store is swappable.

Decision: use an unmodified mirror of the last community release (RELEASE.2025-09-07) for local
development only, bound to localhost. Buckets are created with the official aws-cli image.
Cloud environments use real S3/GCS. RustFS is the planned replacement if the mirror breaks.

Consequences: no CVE patches for the local store, so it is never exposed beyond localhost.
