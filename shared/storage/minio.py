import os
import boto3
import pandas as pd
from io import BytesIO
import joblib

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

BUCKET_NAME = "data"
MODEL_BUCKET = "model-storage"

def get_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("MINIO_ENDPOINT"),
        aws_access_key_id=os.getenv("MINIO_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("MINIO_SECRET_KEY"),
    )


def ensure_bucket(client, bucket_name):
    buckets = [b["Name"] for b in client.list_buckets()["Buckets"]]
    if bucket_name not in buckets:
        client.create_bucket(Bucket=bucket_name)


# =========================
# SAVE
# =========================
def save_parquet(df: pd.DataFrame, layer: str, filename: str):
    """
    layer: bronze / silver / gold
    """
    client = get_client()
    ensure_bucket(client, BUCKET_NAME)

    buffer = BytesIO()
    df.to_parquet(buffer, index=False)
    buffer.seek(0)

    key = f"{layer}/{filename}.parquet"

    client.upload_fileobj(buffer, BUCKET_NAME, key)

    logger.info(f"✅ Saved → {BUCKET_NAME}/{key}")


# other files
def upload_file(buffer, bucket_name, key):
    client = get_client()
    
    ensure_bucket(client, MODEL_BUCKET)
    
    # Ensure the buffer is at the start
    buffer.seek(0)
    client.upload_fileobj(buffer, bucket_name, key)
    logger.info(f"✅ Uploaded to MinIO → {bucket_name}/{key}")


# =========================
# LOAD
# =========================
def load_parquet(layer: str, filename: str) -> pd.DataFrame:
    client = get_client()

    key = f"{layer}/{filename}.parquet"

    buffer = BytesIO()
    client.download_fileobj(BUCKET_NAME, key, buffer)
    buffer.seek(0)

    df = pd.read_parquet(buffer)

    logger.info(f"📂 Loaded → {BUCKET_NAME}/{key}")

    return df


# =========================
# CHECK
# =========================
def exists(layer: str, filename: str) -> bool:
    client = get_client()
    key = f"{layer}/{filename}.parquet"

    try:
        client.head_object(Bucket=BUCKET_NAME, Key=key)
        return True
    except:
        return False

def get_url(layer: str, filename: str) -> str:
    """Returns the full HTTP URL for the object."""
    endpoint = os.getenv("MINIO_ENDPOINT").rstrip('/')
    return f"{endpoint}/{BUCKET_NAME}/{layer}/{filename}.parquet"


def save_preprocessor_to_minio(preprocessor, filename: str):
    """
    Saves the preprocessor blueprint directly to MinIO.
    """
    # 1. Dump the preprocessor into an in-memory buffer
    buffer = BytesIO()
    joblib.dump(preprocessor, buffer)
    
    # 2. Define the path (key) inside the bucket
    key = f"blueprints/{filename}"
    
    # 3. Use the minio helper to upload
    upload_file(buffer, MODEL_BUCKET, key)


def load_preprocessor_from_minio(filename: str):
    """Load preprocessor blueprint from MinIO into memory."""
    client = get_client()
    key = f"blueprints/{filename}"

    buffer = BytesIO()
    client.download_fileobj(MODEL_BUCKET, key, buffer)
    buffer.seek(0)

    preprocessor = joblib.load(buffer)
    logger.info(f"📂 Loaded preprocessor from MinIO → {MODEL_BUCKET}/{key}")
    return preprocessor
