# src/train.py
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_tree_preprocessor

SCORING_METRICS = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "log_loss": "neg_log_loss",
    "f1": "f1",
    "recall": "recall",
    "accuracy": "accuracy",
}


def hash_dataframe(df: pd.DataFrame) -> str:
    """Return a 16-character SHA-256 digest of the DataFrame's values and index."""
    raw_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()[:16]


def summarize_cv(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, cv) -> dict:
    """Cross_validate logic and return structured numeric scoring metrics."""
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=SCORING_METRICS, n_jobs=-1)
    return {
        "roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
        "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        "pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
        "pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
        "log_loss_mean": round(float(-scores["test_log_loss"].mean()), 4),
        "recall_mean": round(float(scores["test_recall"].mean()), 4),
        "f1_mean": round(float(scores["test_f1"].mean()), 4),
        "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
    }


def evaluate_holdout(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate final fitted pipeline on the untouched holdout set."""
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "log_loss": round(float(log_loss(y_test, probs)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
    }


def train_and_serialize(data_path: str, artifact_dir: str = "artifacts"):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["HeartDisease"])
    y = df["HeartDisease"]

    # Match your notebook's train/test split (adjust test_size/random_state if needed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline([
        ("prep", build_tree_preprocessor()),
        ("model", XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_metrics = summarize_cv(pipeline, X_train, y_train, skf)

    # Fit on X_train, score untouched X_test, then refit on full X/y for production
    pipeline.fit(X_train, y_train)
    holdout_metrics = evaluate_holdout(pipeline, X_test, y_test)

    pipeline.fit(X, y)

    out_path = Path(artifact_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, out_path / "model.joblib", compress=3)
    with open(out_path / "model.pkl", "wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "model_name": "heart_failure_xgb_pipeline",
        "model_version": "0.1.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hash_dataframe(df),
        "n_rows_total": int(len(df)),
        "features": list(X.columns),
        "cv_metrics_train": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
        },
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"CV ROC-AUC: {cv_metrics['roc_auc_mean']} ± {cv_metrics['roc_auc_std']} | Holdout ROC-AUC: {holdout_metrics['roc_auc']}")


if __name__ == "__main__":
    train_and_serialize("data/heart.csv")