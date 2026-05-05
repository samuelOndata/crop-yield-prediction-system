# 🌾 AgriYield AI: End-to-End Crop Yield Prediction System

**AgriYield AI** is a containerized MLOps platform designed to provide accurate crop yield forecasts for the Indian agricultural sector. By combining historical crop data with real-time environmental insights from NASA and ISRIC, this system empowers farmers to move beyond traditional guesswork and adapt to a changing climate.

## 🚜 The Problem
Most small-scale farmers in India rely on ancestral knowledge and previous seasonal experience. However, rapid climate shifts have rendered these traditional methods unreliable. This automated system provides a scientific baseline for predicting productivity, helping to secure livelihoods and food security through data-driven decision-making.

---

## 🏗️ System Architecture

The system is built as a series of decoupled, containerized microservices that communicate through a centralized Data Lake (MinIO) and an MLflow Model Registry.

![alt text](./assets/image-1.png)

### 1. Ingestion Pipeline
*   **Crop Data:** Historical data (1997–2020) including crop types, seasons, states, and yields.
*   **Weather Data (NASA POWER API):** Fetches daily temperature, humidity, solar radiation, and rainfall.
*   **Soil Data (ISRIC SoilGrids):** Rest API integration to retrieve pH, Nitrogen, Clay, and Organic Carbon levels based on state coordinates (Latitude/Longitude).
*   **Storage:** Raw data is landed in the **MinIO Data Lake**.

### 2. Feature Engineering Pipeline
*   **Processing:** Cleans, aggregates (daily weather to seasonal averages), and merges diverse data sources into a unified "Gold" dataset.
*   **Preprocessing Blueprint:** Fits a transformation pipeline (handling categorical encoding and numerical scaling) and exports a `preprocessor_blueprint.joblib` to ensure consistency between training and inference.
*   **Output:** Versioned features stored in MinIO.

### 3. Training & Registry Pipeline (MLflow)
*   **Algorithms:** Lasso, Ridge, RandomForest, XGBoost, and CatBoost.
*   **Optimization:** Automated hyperparameter tuning via `GridSearchCV` using cross-validation on the training set.
*   **Champion/Challenger Logic:** 
    *   The system automatically compares the new best model's **RMSE** against the current registered **Champion**.
    *   If the new model performs better, it is promoted to **Champion**, and the previous one is tagged as **Challenger**.
    *   The live champion is automatically persisted to MinIO for production use.

### 4. Inference API (FastAPI)
*   **`POST /predict`**: Applies the preprocessing blueprint and champion model to incoming farm data to return yield predictions.
*   **`GET /health`**: Monitors model availability and system health.
*   **`GET /predictions`**: Retrieves historical logs from a **PostgreSQL** database for auditing and monitoring.

### 5. UI App (Streamlit)
*   **Prediction Form:** A user-friendly interface for inputting environmental and crop parameters.
*   **Monitoring Dashboard:** Visualizes prediction trends, model performance KPIs, and historical data insights.

---

## 📂 Project Structure

```text
├───assets
├───data_storage
├───model_storage
├───notebook
├───services
│   ├───database
│   ├───feature_pipeline
│   │   └───feature_pipeline
│   ├───inference_api
│   │   └───inference_api
│   ├───ingest_pipeline
│   │   └───ingest_pipeline
│   ├───train_pipeline
│   │   └───train_pipeline
│   └───ui_app
│       └───ui_app
│           └───pages
├───shared
│   └───storage
```

## 🛠️ Tech Stack
Languages: Python 3.11+

Machine Learning: Scikit-Learn, XGBoost, CatBoost, SHAP

API Framework: FastAPI, Uvicorn

Frontend: Streamlit

Ops/Data: MLflow, Docker, MinIO, PostgreSQL

## 🚀 Deployment

### 1. Prerequisites
*   **Docker and Docker Compose** installed.
*   **Network Access** for NASA and ISRIC API calls.

### 2. Environment Setup
Before running the system, you must configure your credentials. The project includes a template for the required variables.

1.  Locate the `.env.example` file in the root directory.
2.  Rename it to `.env`:
    ```bash
    cp .env.example .env
    ```
3.  Open `.env` and fill in your specific credentials (API keys, MinIO access keys, and Postgres passwords).

### 3. Installation & Execution

**Spin up the infrastructure:**
```bash
docker-compose up --build -d
```

3. **Pipeline Execution Order:**
   *   **Ingest:** `docker compose run --rm ingest_pipeline`
   *   **Features:** `docker compose run --rm feature_pipeline`
   *   **Train:** `docker compose run --rm train_pipeline`
   *   **Inference API:** `docker compose up inference_api`
   *   **Streamlit app:** `docker compose up ui_app`
   *   **UI:** Access the dashboard at `http://localhost:8501`
   *   **S3 Bucket:** Access the object storage at `http://localhost:9001/`
   *   **API:** Access the local api at `http://localhost:8001/`
   *   **Stop Process:** To shutdown all containers `docker compose down`

---

## 📊 Dataset Specifications
*   **Data Shape:** `(19689, 13)`
*   **Target Variable:** Yield (Quintal/Hectare)
*   **Temporal Range:** 1997 - 2020
*   **Geographic Scope:** All major Indian States

---

## Streamlit app preview
![My streamlit app](./assets/ai_overview.png)



## 🛡️ License
Distributed under the MIT License.

---
**AgriYield AI** — *Modernizing Indian Agriculture through Data.*