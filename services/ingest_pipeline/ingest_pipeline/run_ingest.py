# data ingestion from various sources

import os
import json
import requests
import pandas as pd
import numpy as np
import time
import kagglehub
import pathlib
from pathlib import Path

# Shared MinIO storage utilities
from shared.storage.minio import save_parquet, exists

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

RAW_DIR = Path("/app/data_storage/")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# =============================
# Config
# =============================
def load_config(config_path=None):
    path = os.getenv("CONFIG_PATH", config_path or "/app/ingest_config.json")
    
    try:
        with open(path, "r") as f:
            config = json.load(f)
        logger.info(f"✅ Config loaded from {path}")
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Config not found at {path}")

# =============================
# Weather ingestion
# =============================
def fetch_weather(config):
    logger.info("🌐 Fetching weather data...")
    
    states = config["states"]
    params = config["params"]
    start = config["period_range"]["start"]
    end = config["period_range"]["end"]
    url = config["nasa_api_url"]

    all_data = []

    for state, coords_list in states.items():
        for lat, lon in coords_list:
            query = {
                "parameters": params,
                "community": "AG",
                "longitude": lon,
                "latitude": lat,
                "start": start,
                "end": end,
                "format": "JSON"
            }

            response = requests.get(url, params=query)
            data = response.json()

            records = data["properties"]["parameter"]

            df = pd.DataFrame({
                "date": list(records["T2M"].keys()),
                "temperature": list(records["T2M"].values()),
                "rainfall": list(records["PRECTOTCORR"].values()),
                "solar_radiation": list(records["ALLSKY_SFC_SW_DWN"].values()),
                "humidity": list(records["RH2M"].values())
            })

            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
            df["state"] = state

            all_data.append(df)
            
            logger.info(f"✔ {state} fetched")
            
            time.sleep(0.5)

    final_df = pd.concat(all_data, ignore_index=True)

    logger.info(f"Weather shape: {final_df.shape}")

    return final_df


# =============================
# Agri ingestion (Kaggle)
# =============================
def fetch_agri():
    
    logger.info("📥 Fetching agricultural data...")

    cache_path = kagglehub.dataset_download(
        "akshatgupta7/crop-yield-in-indian-states-dataset"
    )

    file_path = Path(cache_path) / "crop_yield.csv"

    if not file_path.exists():
        raise FileNotFoundError("❌ crop_yield.csv not found")

    df = pd.read_csv(file_path)
    logger.info(f"Agri shape: {df.shape}")
    return df


# =============================
# Soil ingestion
# =============================
def fetch_soil(config):
    logger.info("🌍 Fetching soil data...")

    states = config["states"]
    url = config["soil_api_url"]
    soil_params = config["properties"]
    depths = config["depths"]

    soil_data = []

    for state, coords in states.items():
        lat, lon = coords[0]

        params = {
            "lon": lon,
            "lat": lat,
            "property": soil_params,
            "depth": depths,
            "value": "mean"
        }

        try:
            res = requests.get(url, params=params, timeout=20)

            if res.status_code == 200:
                data = res.json()
                layers = data["properties"]["layers"]

                record = {"state": state}

                for layer in layers:
                    name = layer["name"]
                    values = [d["values"]["mean"] for d in layer["depths"]]
                    clean = [v for v in values if v is not None]

                    avg = np.mean(clean) if clean else np.nan

                    mapping = {
                        "phh2o": ("ph", 10),
                        "nitrogen": ("nitrogen", 100),
                        "soc": ("organic_carbon", 10),
                        "clay": ("clay_content", 10)
                    }

                    if name in mapping:
                        col, div = mapping[name]
                        record[col] = avg / div if not np.isnan(avg) else np.nan

                soil_data.append(record)
                logger.info(f"✔ {state} soil fetched")

            else:
                logger.warning(f"⚠ {state} failed ({res.status_code})")

            time.sleep(3)

        except Exception as e:
            logger.error(f"❌ Error {state}: {e}")

    df = pd.DataFrame(soil_data)
    logger.info(f"Soil shape: {df.shape}")
    return df


# =============================
# Check existing data
# =============================
# check if bronze exists inside minio
def bronze_exists():
    files = ["bronze_weather", "bronze_agri", "bronze_soil"]
    return all(exists("bronze", f) for f in files)


def run_ingest():
    logger.info("🔍 Checking Bronze layer...")

    if bronze_exists():
        logger.warning("⏭️ Data already exists. Skipping ingestion.")
        return
    else:
        logger.info("🚀 Starting ingestion...")

    config = load_config()

    weather = fetch_weather(config)
    agri = fetch_agri()
    soil = fetch_soil(config)

    save_parquet(weather, "bronze", "bronze_weather")
    save_parquet(agri, "bronze", "bronze_agri")
    save_parquet(soil, "bronze", "bronze_soil")

# =============================
# Main pipeline
# =============================
def main():
    run_ingest()

    logger.info("✅ Ingestion complete. Run features pipeline next.")


if __name__ == "__main__":
    main()
