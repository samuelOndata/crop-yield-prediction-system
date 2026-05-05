import os
from pathlib import Path
from dataclasses import dataclass, field

MODEL_STORAGE = Path(os.environ.get("MODEL_STORAGE", "/app/model_storage"))

@dataclass
class TrainConfig:
    # Data Paths
    model_storage: Path = MODEL_STORAGE

    # Experiment Tracking
    
    experiment_name: str = "Crop_Yield_Prediction"
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    test_size: float = 0.2
    random_state: int = 42
    
    # Model Hyperparameters (Example for 3 models)
    
    rf_params: dict = field(default_factory=lambda: {"n_estimators": 100, "max_depth": 10, "n_jobs": 1, "random_state": 42})
    xgb_params: dict = field(default_factory=lambda: {"learning_rate": 0.1, "n_estimators": 200})
    cat_params: dict = field(default_factory=lambda: {"iterations": 500, "depth": 6})
    lr_params: dict = field(default_factory=lambda: {"alpha": 1.0, "fit_intercept": True})

    # Hyperparameter Tuning Grids (Optional, for future use)
    
    rf_grid: dict = field(default_factory=lambda: {
        "model__n_estimators": [50, 100],
        "model__max_depth": [10, None],
        "model__min_samples_split": [2, 5]
    })

    xgb_grid: dict = field(default_factory=lambda: {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.01, 0.1],
        "model__max_depth": [3, 6]
    })

    cat_grid: dict = field(default_factory=lambda: {
        "model__iterations": [100, 500],
        "model__depth": [4, 6],
        "model__learning_rate": [0.05, 0.1]
    })
    
    lr_grid: dict = field(default_factory=lambda: {
        "model__alpha": [0.1, 1.0, 10.0],
        "model__fit_intercept": [True, False]
    })