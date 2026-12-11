"""Train and evaluate ML models for late payment risk and delay duration."""

import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from xgboost import XGBClassifier, XGBRegressor

from Database.config import DATA_PROCESSED_DIR, MODELS_DIR
from Database.db import get_engine
from Machine_Learning.features import build_features, get_feature_columns


def assign_risk_level(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def train_classification_models(X_train, y_train, X_test, y_test):
    """Train candidate classifiers and return best model + metrics table."""
    candidates = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {}
    best_name, best_model, best_auc = None, None, -1.0

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)

        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(auc), 4),
        }

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = model

    return best_name, best_model, results


def train_regression_models(X_train, y_train, X_test, y_test):
    """Train candidate regressors for delay_days and return best model + metrics."""
    candidates = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        ),
    }

    results = {}
    best_name, best_model, best_mae = None, None, float("inf")

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0, None)
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)

        results[name] = {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
        }

        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_model = model

    return best_name, best_model, results


def compute_top_shap_features(model, X_sample: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Compute mean absolute SHAP importance for the selected classifier."""
    if isinstance(model, Pipeline):
        X_transformed = model.named_steps["scaler"].transform(X_sample)
        explainer = shap.LinearExplainer(model.named_steps["model"], X_transformed)
        shap_vals = explainer.shap_values(X_transformed)
    else:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance = pd.Series(mean_abs, index=X_sample.columns).sort_values(ascending=False)
    return [
        {"feature": feat, "mean_abs_shap": round(float(val), 4)}
        for feat, val in importance.head(top_n).items()
    ]


def save_predictions_to_mysql(pred_df: pd.DataFrame) -> None:
    """Write test-set ML predictions into MySQL 'predictions' table."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM predictions"))

    pred_df.to_sql(
        "predictions", con=engine, if_exists="append", index=False, method="multi", chunksize=500
    )


def main() -> None:
    df = build_features(save_csv=True)
    feature_cols = get_feature_columns(df)

    # Chronological 80/20 split
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train, X_test = train_df[feature_cols], test_df[feature_cols]
    y_train_cls, y_test_cls = train_df["is_late"], test_df["is_late"]
    y_train_reg, y_test_reg = train_df["delay_days"], test_df["delay_days"]

    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)} | Features: {len(feature_cols)}")

    best_clf_name, best_clf, clf_results = train_classification_models(
        X_train, y_train_cls, X_test, y_test_cls
    )
    print("\n--- Classification Results (is_late) ---")
    for name, m in clf_results.items():
        print(f"{name:20s} -> {m}")
    print(f"Best Classifier: {best_clf_name}")

    best_reg_name, best_reg, reg_results = train_regression_models(
        X_train, y_train_reg, X_test, y_test_reg
    )
    print("\n--- Regression Results (delay_days) ---")
    for name, m in reg_results.items():
        print(f"{name:22s} -> {m}")
    print(f"Best Regressor: {best_reg_name}")

    top_shap = compute_top_shap_features(best_clf, X_test, top_n=6)
    print("\n--- Top SHAP Features ---")
    for item in top_shap:
        print(f"  {item['feature']}: {item['mean_abs_shap']}")

    # Save models and metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_clf, MODELS_DIR / "clf_model.joblib")
    joblib.dump(best_reg, MODELS_DIR / "reg_model.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "feature_columns.joblib")

    metrics_payload = {
        "best_classifier": best_clf_name,
        "classification_metrics": clf_results,
        "best_regressor": best_reg_name,
        "regression_metrics": reg_results,
        "top_shap_features": top_shap,
    }
    (MODELS_DIR / "ml_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Generate test predictions and persist to MySQL + CSV
    probs = best_clf.predict_proba(X_test)[:, 1]
    pred_late = (probs >= 0.50).astype(int)
    pred_delay = np.clip(best_reg.predict(X_test), 0, None).round(2)
    pred_dates = (
        pd.to_datetime(test_df["due_date"])
        + pd.to_timedelta(np.round(pred_delay).astype(int), unit="D")
    ).dt.date

    predictions_out = pd.DataFrame(
        {
            "invoice_id": test_df["invoice_id"].values,
            "predicted_is_late": pred_late,
            "delay_probability": np.round(probs, 4),
            "predicted_delay_days": pred_delay,
            "predicted_payment_date": pred_dates.values,
            "risk_level": [assign_risk_level(p) for p in probs],
            "model_version": f"{best_clf_name}_{best_reg_name}_v1",
        }
    )

    save_predictions_to_mysql(predictions_out)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    predictions_out.to_csv(DATA_PROCESSED_DIR / "ml_predictions.csv", index=False)
    print(f"\nSaved {len(predictions_out)} test predictions to MySQL 'predictions' table and CSV.")


if __name__ == "__main__":
    main()
