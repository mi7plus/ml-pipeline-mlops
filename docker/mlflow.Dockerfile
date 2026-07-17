# The base image is pinned to the same MLflow version as the client in pyproject.toml.
# Tracking client/server mismatches surface as confusing API errors rather than a clean
# version complaint, so the two are kept deliberately in lockstep.
FROM ghcr.io/mlflow/mlflow:v3.14.0

# Not in the base image: psycopg2 for the Postgres backend store, boto3 for pushing
# artifacts to MinIO over the S3 API.
RUN pip install --no-cache-dir \
        psycopg2-binary==2.9.10 \
        boto3==1.40.40

EXPOSE 5000
