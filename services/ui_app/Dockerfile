FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only the UI requirements
COPY services/ui_app/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the specific service folder
COPY services/ui_app/ui_app /app/ui_app/

# Make shared utilities available to the container
COPY shared/ /app/shared/

# This ensures Python finds the ui_app and shared modules
ENV PYTHONPATH="/app"

# Expose Streamlit's default port
EXPOSE 8501

# Run the app as a module
CMD ["streamlit", "run", "ui_app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]