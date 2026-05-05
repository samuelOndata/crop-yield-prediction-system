import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

import os
import pandas as pd
import matplotlib.pyplot as plt
import shap
from io import BytesIO
import joblib
import datetime

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from shared.storage.minio import exists, load_parquet, load_preprocessor_from_minio, upload_file, MODEL_BUCKET
from train_pipeline.config import TrainConfig

import logging
from shared.logger import setup_logger

setup_logger()
logger = logging.getLogger(__name__)

REGISTRY_NAME = "CropYieldPipeline"


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def save_champion_to_minio(run_id: str, model_name: str, version: str):
    """Load the champion pipeline from MLflow and persist it to MinIO."""
    pipeline = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    buffer = BytesIO()
    joblib.dump(pipeline, buffer)

    key = f"champion/champion_pipeline.joblib"
    upload_file(buffer, MODEL_BUCKET, key)
    logger.info(f"✅ Champion model saved to MinIO → {MODEL_BUCKET}/{key}")

def evaluate(pipeline, X_test, y_test):
    preds = pipeline.predict(X_test)
    y = y_test.values.ravel()
    return {
        "rmse": root_mean_squared_error(y, preds),
        "mae":  mean_absolute_error(y, preds),
        "r2":   r2_score(y, preds),
    }


def log_dataset(X, y, split):
    df = X.copy()
    df["target"] = y.values
    dataset = mlflow.data.from_pandas(df, name=f"crop_yield_{split}", targets="target")
    mlflow.log_input(dataset, context=split)
    path = f"dataset_{split}.parquet"
    df.to_parquet(path, index=False)  
    mlflow.log_artifact(path, artifact_path="datasets")
    
    # Save extra local copy
    os.makedirs("/app/data_storage", exist_ok=True)
    df.to_parquet(f"/app/data_storage/{path}", index=False)


def log_shap(pipeline, X_train):
    X_sample = X_train.sample(min(500, len(X_train)), random_state=42)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_processed = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_processed)
    elif model.__class__.__name__ in ["Ridge", "Lasso"]:
        explainer = shap.LinearExplainer(model, X_processed)
        shap_vals = explainer.shap_values(X_processed)
    else:
        explainer = shap.KernelExplainer(model.predict, X_processed[:100])
        shap_vals = explainer.shap_values(X_processed[:100])

    plt.figure()
    shap.summary_plot(shap_vals, X_processed, feature_names=feature_names, show=False)
    plt.savefig("shap_summary.png", bbox_inches="tight")
    mlflow.log_artifact("shap_summary.png", artifact_path="explainability")
    plt.close()


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────

def run_all_models(models, param_grids, X_train, y_train, X_test, y_test, preprocessor):
    """
    Train every model twice: once base, once tuned.
    Each run is logged to MLflow as a child run.
    Returns all results sorted by RMSE (best first).
    """
    results = []

    for model_name, model in models.items():

        # ── Base run (no tuning) ──────────────────────────────────────────
        with mlflow.start_run(run_name=f"{model_name}_Base", nested=True) as run:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])
            pipeline.fit(X_train, y_train.values.ravel())
            metrics = evaluate(pipeline, X_test, y_test)

            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("variant", "base")
            mlflow.log_params(pipeline.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, "model")

            results.append({
                "label": f"{model_name}_Base",
                "model_name": model_name,
                "run_id": run.info.run_id,
                **metrics,
            })
            logger.info(f"  {model_name}_Base   RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")

        # ── Tuned run (GridSearchCV if a grid is defined) ─────────────────
        with mlflow.start_run(run_name=f"{model_name}_Tuned", nested=True) as run:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])
            grid = param_grids.get(model_name, {})

            if grid:
                gs = GridSearchCV(
                    pipeline, grid,
                    cv=3, scoring="neg_root_mean_squared_error",
                    n_jobs=-1, verbose=0,
                )
                gs.fit(X_train, y_train.values.ravel())
                best_pipeline = gs.best_estimator_
                best_params = gs.best_params_
            else:
                pipeline.fit(X_train, y_train.values.ravel())
                best_pipeline = pipeline
                best_params = pipeline.get_params()

            metrics = evaluate(best_pipeline, X_test, y_test)

            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("variant", "tuned")
            mlflow.log_params(best_params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(best_pipeline, "model")

            results.append({
                "label": f"{model_name}_Tuned",
                "model_name": model_name,
                "run_id": run.info.run_id,
                **metrics,
            })
            logger.info(f"  {model_name}_Tuned  RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")

    results.sort(key=lambda r: r["rmse"])
    return results


def train__test_split(X, y, config):
    # train 80%  and test 20% split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=X['crop']
    )
    
    return X_train, y_train, X_test, y_test

# ─────────────────────────────────────────────
# Registry: champion / challenger
# ─────────────────────────────────────────────

def get_champion_rmse():
    """
    Returns the RMSE and version of the current champion, or None if there isn't one.
    The champion is whichever registered version has the tag  role=champion.
    """
    client = MlflowClient()

    try:
        versions = client.search_model_versions(f"name='{REGISTRY_NAME}'")
    except Exception:
        return None

    for v in versions:
        if v.tags.get("role") == "champion":
            run = client.get_run(v.run_id)
            return {
                "version": v.version,
                "rmse": float(run.data.metrics["rmse"]),
            }

    return None


def update_registry(best):
    """
    Register the best model from this training session.

    - If no champion exists yet         → becomes champion automatically
    - If its RMSE beats the champion    → becomes champion, old one becomes challenger
    - If its RMSE does not beat         → registered as candidate, champion unchanged
    """
    client = MlflowClient()

    # 1. Register the model
    result  = mlflow.register_model(f"runs:/{best['run_id']}/model", REGISTRY_NAME)
    version = result.version

    # 2. Attach useful tags so you can see them in the MLflow UI
    client.set_model_version_tag(REGISTRY_NAME, version, "model_name", best["model_name"])
    client.set_model_version_tag(REGISTRY_NAME, version, "rmse", str(round(best["rmse"], 6)))
    client.set_model_version_tag(REGISTRY_NAME, version, "r2", str(round(best["r2"], 6)))

    # 3. Champion / challenger decision
    champion = get_champion_rmse()

    if champion is None:
        # No champion yet → this is the first model ever registered
        client.set_model_version_tag(REGISTRY_NAME, version, "role", "champion")
        save_champion_to_minio(best["run_id"], best["model_name"], version)  # ← new
        logger.info(f"\n🏆 First model registered. v{version} ({best['model_name']}) is now champion.")

    elif best["rmse"] < champion["rmse"]:
        # New model is better → promote it, demote the old champion
        client.set_model_version_tag(REGISTRY_NAME, champion["version"], "role", "challenger")
        client.set_model_version_tag(REGISTRY_NAME, version, "role", "champion")
        save_champion_to_minio(best["run_id"], best["model_name"], version)  # ← new
        logger.info(f"\n🏆 New champion! v{version} ({best['model_name']}) RMSE={best['rmse']:.4f}")
        logger.info(f"   Old champion v{champion['version']} is now challenger (RMSE={champion['rmse']:.4f})")

    else:
        # Not better → register but don't promote
        client.set_model_version_tag(REGISTRY_NAME, version, "role", "candidate")
        logger.info(f"\n📊 v{version} ({best['model_name']}) RMSE={best['rmse']:.4f} did not beat champion RMSE={champion['rmse']:.4f}. Registered as candidate.")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def train():
    config = TrainConfig()

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    if not exists("gold", "gold_features"):
        logger.error("❌ Gold data not found in MinIO. Run the feature pipeline first.")
        return

    X = load_parquet("gold", "gold_features")
    y = load_parquet("gold", "gold_target").squeeze()
    
    X_train, y_train, X_test, y_test = train__test_split(X, y, config)

    preprocessor = load_preprocessor_from_minio("preprocessor_blueprint.joblib")

    # base_estimators = [
    #     ("ridge", Ridge(**config.lr_params)),
    #     ("lasso", Lasso(**config.lr_params)),
    #     ("rf",    RandomForestRegressor(**config.rf_params)),
    #     ("xgb",   XGBRegressor(**config.xgb_params)),
    #     ("cat",   CatBoostRegressor(**config.cat_params)),
    # ]

    models = {
        "Ridge":        Ridge(**config.lr_params),
        "Lasso":        Lasso(**config.lr_params),
        "RandomForest": RandomForestRegressor(**config.rf_params),
        "XGBoost":      XGBRegressor(**config.xgb_params),
        "CatBoost":     CatBoostRegressor(**config.cat_params),
        # "Stacking":     StackingRegressor(
        #                     estimators=base_estimators,
        #                     final_estimator=XGBRegressor(**config.xgb_params),
        #                     passthrough=False,
        #                     n_jobs=-1,
        #                 ),
    }

    param_grids = {
        "Ridge":        config.lr_grid,
        "Lasso":        config.lr_grid,
        "RandomForest": config.rf_grid,
        "XGBoost":      config.xgb_grid,
        "CatBoost":     config.cat_grid,
        # "Stacking":     {},   # too expensive to grid search — uses config params as-is
    }

    now = datetime.datetime.now().strftime("%Y-%m-%d__%H:%M")
    with mlflow.start_run(run_name=f"training_session_{now}"):

        logger.info("🚀 Training all models...")
        results = run_all_models(
            models, param_grids,
            X_train, y_train,
            X_test, y_test,
            preprocessor,
        )

        best = results[0]  # sorted by RMSE, index 0 is the best
        logger.info(f"\n🥇 Best this session: {best['label']}  RMSE={best['rmse']:.4f}  R²={best['r2']:.4f}")
        
        # log shap values for best model
        best_pipeline = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
        log_shap(best_pipeline, X_train)

        # save comparison table
        summary = pd.DataFrame([{k: v for k, v in r.items() if k != "model"} for r in results])
        summary.to_csv("run_summary.csv", index=False)
        mlflow.log_artifact("run_summary.csv", artifact_path="summary")
 
        log_dataset(X_train, y_train, "train")
        log_dataset(X_test,  y_test,  "test")

        update_registry(best)


if __name__ == "__main__":
    train()
    logger.info("✅ Training Session Done.")