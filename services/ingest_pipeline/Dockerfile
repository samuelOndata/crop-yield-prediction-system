FROM python:3.11-slim

WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY services/ingest_pipeline/requirements.txt /app/requirements.txt
COPY services/ingest_pipeline/ingest_config.json /app/ingest_config.json

RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/ingest_pipeline/ingest_pipeline /app/ingest_pipeline

# Make shared utilities available to the container
COPY shared/ /app/shared/

# Let Python find both ingest_pipeline and shared as top-level packages
ENV PYTHONPATH="/app"

CMD ["python", "-m", "ingest_pipeline.run_ingest"]



