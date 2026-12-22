
import time
import joblib
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data import load_data, split_data


# -------------------------------------------------
# MLFLOW CONFIGURATION
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EXPERIMENT_NAME = "telco-churn"


# -------------------------------------------------
# SEARCH SPACE
# -------------------------------------------------

SEARCH_SPACE = {
    "logistic_regression": {
        "C": (float, 0.001, 100.0)
    },

    "random_forest": {
        "n_estimators": (int, 50, 500),
        "max_depth": (int, 2, 20),
        "min_samples_leaf": (int, 1, 20)
    },

    "xgboost": {
        "n_estimators": (int, 50, 500),
        "max_depth": (int, 2, 10),
        "learning_rate": (float, 0.01, 0.3),
        "subsample": (float, 0.5, 1.0)
    },

    "lightgbm": {
        "n_estimators": (int, 50, 500),
        "num_leaves": (int, 4, 64),
        "max_depth": (int, 2, 12),
        "learning_rate": (float, 0.01, 0.3)
    }
}

ALLOWED_CLASS_WEIGHT = {"balanced", None}
THRESHOLD_RANGE = (0.1, 0.9)


# -------------------------------------------------
# CONFIGURATION VALIDATION
# -------------------------------------------------

def validate_config(config):

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")

    model = config.get("model")

    if model not in SEARCH_SPACE:
        raise ValueError(f"Unsupported model: {model}")

    params = config.get("params", {})

    if not isinstance(params, dict):
        raise ValueError("Model parameters must be a dictionary.")

    for name, value in params.items():

        if name not in SEARCH_SPACE[model]:
            raise ValueError(f"Invalid parameter: {name}")

        param_type, low, high = SEARCH_SPACE[model][name]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric.")

        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")

        if param_type is int and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    class_weight = config.get("class_weight", None)

    if class_weight not in ALLOWED_CLASS_WEIGHT:
        raise ValueError("Invalid class_weight.")

    scale_numeric = config.get("scale_numeric", True)

    if not isinstance(scale_numeric, bool):
        raise ValueError("scale_numeric must be True or False.")

    threshold = config.get("threshold", 0.5)

    if not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be numeric.")

    if not THRESHOLD_RANGE[0] <= threshold <= THRESHOLD_RANGE[1]:
        raise ValueError("Threshold must be between 0.1 and 0.9.")

    return {
        "model": model,
        "params": params.copy(),
        "scale_numeric": scale_numeric,
        "class_weight": class_weight,
        "threshold": float(threshold)
    }


# -------------------------------------------------
# MODEL BUILDING
# -------------------------------------------------

def _build_model(config):

    model_name = config["model"]
    params = config["params"]
    class_weight = config["class_weight"]

    if model_name == "logistic_regression":

        model = LogisticRegression(
            C=params.get("C", 1.0),
            class_weight=class_weight,
            max_iter=1000,
            random_state=42
        )

    elif model_name == "random_forest":

        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 10),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "xgboost":

        model = XGBClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 3),
            learning_rate=params.get("learning_rate", 0.1),
            subsample=params.get("subsample", 1.0),
            scale_pos_weight=1,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "lightgbm":

        model = LGBMClassifier(
            n_estimators=params.get("n_estimators", 100),
            num_leaves=params.get("num_leaves", 31),
            max_depth=params.get("max_depth", 5),
            learning_rate=params.get("learning_rate", 0.1),
            class_weight=class_weight,
            random_state=42,
            verbosity=-1,
            n_jobs=-1
        )

    else:
        raise ValueError("Unsupported model.")

    return model


# -------------------------------------------------
# PIPELINE BUILDING
# -------------------------------------------------

def _build_pipeline(X_train, config):

    numeric_columns = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    transformers = []

    if numeric_columns:

        if config["scale_numeric"]:
            numeric_transformer = StandardScaler()
        else:
            numeric_transformer = "passthrough"

        transformers.append(
            ("numeric", numeric_transformer, numeric_columns)
        )

    if categorical_columns:

        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    model = _build_model(config)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# -------------------------------------------------
# DATA LOADING
# -------------------------------------------------

def _get_data():

    data = load_data()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)

    return X_train, X_val, X_test, y_train, y_val, y_test


# -------------------------------------------------
# MODEL EVALUATION
# -------------------------------------------------

def _score(model, X, y, threshold):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        )
    }


# -------------------------------------------------
# RUN EXPERIMENT
# -------------------------------------------------

def run_experiment(
    config,
    run_name="ml_experiment",
    mlflow_experiment=EXPERIMENT_NAME
):

    try:

        config = validate_config(config)

        X_train, X_val, X_test, y_train, y_val, y_test = _get_data()

        pipeline = _build_pipeline(X_train, config)

        mlflow.set_experiment(mlflow_experiment)

        with mlflow.start_run(run_name=run_name):

            start_time = time.time()

            pipeline.fit(X_train, y_train)

            train_seconds = time.time() - start_time

            metrics = _score(
                pipeline,
                X_val,
                y_val,
                config["threshold"]
            )

            metrics["train_seconds"] = float(train_seconds)

            mlflow.log_param("model", config["model"])

            mlflow.log_param(
                "scale_numeric",
                config["scale_numeric"]
            )

            mlflow.log_param(
                "class_weight",
                str(config["class_weight"])
            )

            mlflow.log_param(
                "threshold",
                config["threshold"]
            )

            for name, value in config["params"].items():
                mlflow.log_param(name, value)

            mlflow.log_metrics({
                "val_f1": metrics["f1"],
                "val_roc_auc": metrics["roc_auc"],
                "val_precision": metrics["precision"],
                "val_recall": metrics["recall"],
                "val_train_seconds": train_seconds
            })

            print(f"\nExperiment: {run_name}")
            print("Model:", config["model"])
            print("F1:", metrics["f1"])
            print("ROC-AUC:", metrics["roc_auc"])

        return {
            "config": config,
            "metrics": metrics
        }

    except Exception as error:

        return {
            "error": str(error)
        }


# -------------------------------------------------
# FINAL TEST EVALUATION
# -------------------------------------------------

def evaluate_on_test(config):

    config = validate_config(config)

    X_train, X_val, X_test, y_train, y_val, y_test = _get_data()

    X_full_train = pd.concat(
        [X_train, X_val],
        ignore_index=True
    )

    y_full_train = pd.concat(
        [y_train, y_val],
        ignore_index=True
    )

    pipeline = _build_pipeline(X_full_train, config)

    pipeline.fit(X_full_train, y_full_train)

    # Create models folder
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save trained model
    model_path = models_dir / "best_model.pkl"
    joblib.dump(pipeline, model_path)

    print(f"\nBest model saved successfully: {model_path}")

    return _score(
        pipeline,
        X_test,
        y_test,
        config["threshold"]
    )


# -------------------------------------------------
# QUICK TEST
# -------------------------------------------------

if __name__ == "__main__":

    test_config = {
        "model": "logistic_regression",
        "params": {"C": 0.5},
        "scale_numeric": True,
        "class_weight": "balanced",
        "threshold": 0.5
    }

    result = run_experiment(
        test_config,
        run_name="experiment_file_test"
    )

    print("\nTest Result:")
    print(result)