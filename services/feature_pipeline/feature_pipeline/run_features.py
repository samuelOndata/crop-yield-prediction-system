# Process data for feature engineering
import json
import os
import pathlib
from pathlib import Path

import pandas as pd
import numpy as np
from shared.preprocessor import build_preprocessor, save_preprocessor

from shared.storage.minio import save_parquet, load_parquet, exists, save_preprocessor_to_minio

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

schema_path = Path("/app/data_storage/")
MODEL_STORAGE = Path(os.environ.get("MODEL_STORAGE", "/app/model_storage"))
MODEL_STORAGE.mkdir(parents=True, exist_ok=True)

# check if bronze exisit inside minio
def bronze_exists():
    files = ["bronze_weather", "bronze_agri", "bronze_soil"]
    return all(exists("bronze", f) for f in files)

## Utils
def get_indian_season(df):
    df['date'] = pd.to_datetime(df['date'])
    seasons = []
    years = []

    for date in df['date']:
        month = date.month
        year = date.year

        if month in [4, 5]:
            seasons.append("Summer")
            years.append(year)
        elif month in [6, 7, 8]:
            seasons.append("Kharif")
            years.append(year)
        elif month == 9:
            seasons.append("Autumn")
            years.append(year)
        elif month == 10:
            # October is the 'transition' month
            seasons.append("Autumn")
            years.append(year)
        elif month in [11, 12]:
            seasons.append("Rabi")
            years.append(year)
        elif month in [1, 2]:
            seasons.append("Winter")
            # These months belong to the crop cycle starting the previous year
            years.append(year - 1) 
        else: # March
            seasons.append("Rabi")
            years.append(year - 1)

    df['season'] = seasons
    df['year'] = years
    return df
    

def data_validation(datasets):
    logger.info("\n--- 📋 Data Health Report ---")
    for name, df in datasets.items():
        logger.info(f"\n🔹 Dataset: {name}")
        logger.info(f"   - Shape: {df.shape}")
            
        # Check for Missing Values
        missing = df.isnull().sum().sum()
        if missing > 0:
            logger.warning(f"   - ⚠️ Missing Values: {missing}")
            logger.warning(df.isnull().sum()[df.isnull().sum() > 0]) # Show which columns
        else:
            logger.info("   - ✅ No missing values.")

            # Display Data Types
        logger.info("   - Data Types:")
        logger.info(df.dtypes)
    logger.info("----------------------------\n")

 
def _process_weather(df):
    df = get_indian_season(df)
    
    seasonal = df.groupby(["state", "year", "season"]).agg({
        "temperature": "mean",
        "rainfall": "sum",
        "solar_radiation": "mean",
        "humidity": "mean"
    }).reset_index()
            
    # --- B. Create the 'Whole Year' Season ---
    yearly = df.groupby(["state", "year"]).agg({
        "temperature": "mean",
        "rainfall": "sum",
        "solar_radiation": "mean",
        "humidity": "mean"
    }).reset_index()

    yearly["season"] = "Whole Year"
            
    # --- C. Stack them to see all 5 options ---
    final_silver_df = pd.concat([seasonal, yearly], ignore_index=True)

    final_silver_df = final_silver_df.rename(columns={
        "temperature": "avg_temperature",
        "rainfall": "total_rainfall",
        "solar_radiation": "avg_solar_radiation",
        "humidity": "avg_humidity"
    })
            
    logger.info(f"Weather processed shape: {final_silver_df.shape}")

    return final_silver_df

 
def _process_agri(agri_df):
    agri_df = agri_df.rename(columns={
        "State": "state",
        "Crop_Year": "year",
        "Crop": "crop",
        "Season": "season",
        "Yield": "yield",
    }).drop(columns=["Annual_Rainfall", "Production", "Area", 'Pesticide', 'Fertilizer'], errors='ignore')
    
    logger.info(f"Agri processed shape: {agri_df.shape}")
    logger.info(f"Agri seasons: {agri_df['season'].unique()}")

    return agri_df


def _process_soil(soil_df):
    soil_df = soil_df.fillna(soil_df.median(numeric_only=True))
    
    logger.info(f"Soil processed shape: {soil_df.shape}")
    
    return soil_df


def _merge_datasets(agri_df, weather_df, soil_df):
    """
    Merges Agri, Weather, and Soil data into a single master dataframe.
    """
    logger.info("Starting data integration...")
    for df in [agri_df, weather_df, soil_df]:
        df['state'] = df['state'].str.strip()
        
        if 'season' in df.columns:
            df['season'] = df['season'].str.strip()

    df = agri_df.merge(weather_df, on=["state", "year", "season"], how="left")
    df = df.merge(soil_df, on="state", how="left")
    
    return df


def _process_all(weather_df, agri_df, soil_df):
    logger.info("Starting feature engineering process...")
    # 1. Process each dataset
        
    weather = _process_weather(weather_df)
    agri = _process_agri(agri_df)
    soil = _process_soil(soil_df)

    # Save
    save_parquet(weather, "silver", "silver_weather")
    save_parquet(agri, "silver", "silver_agri")
    save_parquet(soil, "silver", "silver_soil")
        
    logger.info("✅ All data transformed and stored in the Silver layer.")
    return weather, agri, soil


def feature_engineering():
    
    logger.info("🔍 Verifying Bronze data presence...")
    if not bronze_exists():
        logger.error("❌ Error: Bronze data missing. Please run the Ingest Pipeline first.")
        return

    logger.info("🚀 Bronze data confirmed. Starting transformation...")
    
    weather = load_parquet("bronze", "bronze_weather")
    agri = load_parquet("bronze", "bronze_agri")
    soil = load_parquet("bronze", "bronze_soil")
    
    # --- DATA HEALTH CHECK ---
    datasets = {"Weather": weather, "Agri": agri, "Soil": soil}
    data_validation(datasets)
    
    # Proceed with processing
    weather_tf, agri_tf, soil_tf = _process_all(weather, agri, soil)
    
    # Merge
    merged_data = _merge_datasets(agri_tf, weather_tf, soil_tf)
    logger.info(f"Merge Complete. Shape: {merged_data.shape}")
    
    save_parquet(merged_data, "silver", "silver_merged")
    
    # suffle the data
    merged_data = merged_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # columns to drop
    drop_cols = ['yield', 'year']
    
    # Identifying 'yield' as the target
    X = merged_data.drop(columns=drop_cols, errors='ignore') # Drop columns that won't be features
    y = merged_data['yield']
    
    target_column = merged_data[['yield']]

    save_parquet(X, "gold", "gold_features")
    save_parquet(target_column, "gold", "gold_target")
    
    features_schema = {
        "feature_columns": X.columns.tolist(),
        "target": merged_data['yield'].name
    }
    
    with open(schema_path / "features_schema.json", "w") as f:
        json.dump(features_schema, f)
    
    # 3. Identify Column Types automatically
    cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    logger.info(f"Numericals: {num_features}")
    logger.info(f"Categoricals: {cat_features}")
    logger.info(f"Detected {len(num_features)} numerical and {len(cat_features)} categorical columns.")
    preprocessor = build_preprocessor(num_features, cat_features)
    save_preprocessor_to_minio(preprocessor, "preprocessor_blueprint.joblib")
    
    # local save
    save_preprocessor(preprocessor, MODEL_STORAGE / "preprocessor_blueprint.joblib")
    
    
    logger.info("✅ Feature engineering pipeline completed successfully.")
    
def main():
    logger.info("🚀 Starting feature engineering pipeline...")
    feature_engineering()

if __name__ == "__main__":
    main()