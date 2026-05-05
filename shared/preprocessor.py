import joblib
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

def build_preprocessor(num_features, cat_features):
    logger.info("🏗️ Building preprocessing pipeline...")

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocess = ColumnTransformer([
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features)
    ])

    return preprocess

def save_preprocessor(preprocessor, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"✅ Saved preprocessor → {path}")
    return joblib.dump(preprocessor, path)


def load_preprocessor(path: Path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"No preprocessor at {path}")

    logger.info(f"📂 Loading preprocessor → {path}")
    return joblib.load(path)