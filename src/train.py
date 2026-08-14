"""Training pipeline: baseline models, CV, hyperparameter tuning, persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_and_clean
from src.evaluate import format_metrics, regression_metrics
from src.features import FeatureConfig, build_feature_matrix, get_feature_names

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"
METRICS_PATH = MODELS_DIR / "metrics.json"
ARTIFACT_PATH = MODELS_DIR / "solubility_model.joblib"
CONFIG_PATH = MODELS_DIR / "feature_config.json"


def prepare_xy(
    df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, FeatureConfig]:
    """Build X, y from cleaned dataframe."""
    config = config or FeatureConfig()
    smiles = df["smiles"].tolist()
    y_all = df["logS"].values.astype(np.float32)

    X, meta, valid_idx = build_feature_matrix(smiles, config=config)
    y = y_all[valid_idx]
    aligned = df.iloc[valid_idx].reset_index(drop=True)
    logger.info("Feature matrix shape: %s", X.shape)
    return X, y, aligned, config


def get_baseline_models() -> Dict[str, Any]:
    """Return sklearn regressors for comparison."""
    return {
        "linear_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=RANDOM_SEED)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            random_state=RANDOM_SEED,
        ),
    }


def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
) -> Dict[str, float]:
    """Run K-fold CV and return mean MAE, RMSE, R²."""
    kfold = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)
    scores = cross_validate(
        model,
        X,
        y,
        cv=kfold,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )
    return {
        "cv_mae": float(-scores["test_mae"].mean()),
        "cv_rmse": float(-scores["test_rmse"].mean()),
        "cv_r2": float(scores["test_r2"].mean()),
    }


def compare_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[pd.DataFrame, str, Any]:
    """Train baselines, CV on train, evaluate on validation."""
    results: List[Dict[str, Any]] = []
    fitted: Dict[str, Any] = {}

    for name, model in get_baseline_models().items():
        logger.info("Training %s", name)
        cv_metrics = cross_validate_model(model, X_train, y_train)
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_metrics = regression_metrics(y_val, val_pred)

        row = {"model": name, **cv_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
        results.append(row)
        fitted[name] = model
        logger.info("%s — CV: %s | Val: %s", name, cv_metrics, format_metrics(val_metrics))

    comparison = pd.DataFrame(results).sort_values("cv_rmse")
    best_name = comparison.iloc[0]["model"]
    return comparison, best_name, fitted[best_name]


def tune_best_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[Any, Dict[str, Any]]:
    """Randomized search for the top tree-based model."""
    if model_name == "random_forest":
        estimator = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1)
        param_distributions = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
    elif model_name == "gradient_boosting":
        estimator = GradientBoostingRegressor(random_state=RANDOM_SEED)
        param_distributions = {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5],
            "subsample": [0.8, 0.9, 1.0],
        }
    else:
        logger.info("Skipping tuning for %s; refitting on full train.", model_name)
        model = get_baseline_models()[model_name]
        model.fit(X_train, y_train)
        return model, {"note": "no tuning for linear model"}

    search = RandomizedSearchCV(
        estimator,
        param_distributions=param_distributions,
        n_iter=12,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info("Best params: %s", search.best_params_)
    logger.info("Best CV RMSE: %.4f", -search.best_score_)
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_rmse": float(-search.best_score_),
    }


def save_feature_importance_plot(model: Any, feature_names: List[str], out_path: Path) -> None:
    """Plot feature importances for tree-based models."""
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif isinstance(model, Pipeline):
        inner = model.named_steps.get("model")
        if inner is not None and hasattr(inner, "feature_importances_"):
            importances = inner.feature_importances_

    if importances is None:
        logger.warning("Model does not support feature_importances_; skipping plot.")
        return

    # Aggregate Morgan bits into one bucket for readability
    desc_names = list(FeatureConfig().descriptor_names)
    n_desc = len(desc_names)
    agg = []
    labels = []
    for i, name in enumerate(feature_names):
        if i < n_desc:
            agg.append(importances[i])
            labels.append(name)
        elif i == n_desc:
            agg.append(float(np.sum(importances[n_desc:])))
            labels.append("Morgan_fingerprint (sum)")
            break

    idx = np.argsort(agg)[::-1]
    agg = [agg[i] for i in idx]
    labels = [labels[i] for i in idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.barh(labels[::-1], agg[::-1])
    plt.xlabel("Importance")
    plt.title("Feature Importance (Best Model)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("Saved feature importance plot to %s", out_path)


def save_artifacts(
    model: Any,
    config: FeatureConfig,
    metrics: Dict[str, Any],
) -> None:
    """Persist model, config, and metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_config": config.to_dict(),
            "feature_names": get_feature_names(config),
            "target": "logS",
            "target_description": "log solubility (mol/L)",
        },
        ARTIFACT_PATH,
    )
    CONFIG_PATH.write_text(json.dumps(config.to_dict(), indent=2))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logger.info("Saved model artifacts to %s", MODELS_DIR)


def run_training_pipeline() -> Dict[str, Any]:
    """End-to-end training: load data, split, compare, tune, test, save."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    df = load_and_clean()
    config = FeatureConfig()
    X, y, aligned, config = prepare_xy(df, config)

    # Train / val / test — 70 / 15 / 15
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, random_state=RANDOM_SEED
    )  # ~15% of total

    logger.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(y_train),
        len(y_val),
        len(y_test),
    )

    comparison, best_name, _ = compare_models(X_train, y_train, X_val, y_val)
    logger.info("\n%s", comparison.to_string(index=False))

    tuned_model, tune_info = tune_best_model(best_name, X_train, y_train)

    # Final evaluation on held-out test set (once)
    test_pred = tuned_model.predict(X_test)
    test_metrics = regression_metrics(y_test, test_pred)
    logger.info("TEST SET — %s", format_metrics(test_metrics))

    feature_names = get_feature_names(config)
    importance_path = FIGURES_DIR / "feature_importance.png"
    save_feature_importance_plot(tuned_model, feature_names, importance_path)

    full_metrics = {
        "dataset_samples": int(len(df)),
        "feature_count": int(X.shape[1]),
        "best_model": best_name,
        "model_comparison": comparison.to_dict(orient="records"),
        "tuning": tune_info,
        "test_metrics": test_metrics,
        "random_seed": RANDOM_SEED,
    }
    save_artifacts(tuned_model, config, full_metrics)

    comparison.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
    return full_metrics


if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("\n=== Training Complete ===")
    print(json.dumps(metrics["test_metrics"], indent=2))
