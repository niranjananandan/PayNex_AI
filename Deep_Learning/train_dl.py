"""Train an LSTM network on daily MySQL cash inflows and forecast the next 30 days."""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from sqlalchemy import text
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Sequential

from Database.config import DATA_PROCESSED_DIR, MODELS_DIR
from Database.db import get_engine, read_query

LOOKBACK_DAYS = 30
FORECAST_HORIZON = 30
MODEL_VERSION = "lstm_v1.0"


def load_daily_cashflow_series() -> pd.DataFrame:
    """Fetch daily settled cash inflows from MySQL view and fill missing calendar days."""
    df = read_query("SELECT cashflow_date, actual_inflow FROM vw_daily_cashflow")
    if df.empty:
        raise ValueError("No data in vw_daily_cashflow. Run src.ingest first.")

    df["cashflow_date"] = pd.to_datetime(df["cashflow_date"])
    df["actual_inflow"] = df["actual_inflow"].astype(float)

    full_dates = pd.date_range(df["cashflow_date"].min(), df["cashflow_date"].max(), freq="D")
    series = (
        df.set_index("cashflow_date")["actual_inflow"]
        .reindex(full_dates, fill_value=0.0)
        .rename_axis("cashflow_date")
        .reset_index()
    )
    return series


def create_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert 1D scaled series into (samples, lookback, 1) sequences."""
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback : i, 0])
        y.append(values[i, 0])
    X_arr = np.array(X).reshape(-1, lookback, 1)
    y_arr = np.array(y)
    return X_arr, y_arr


def build_lstm_model(lookback: int) -> Sequential:
    """Create a 2-layer LSTM regressor for daily cash inflow."""
    model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def forecast_future_days(
    model: Sequential,
    scaler: MinMaxScaler,
    last_window_scaled: np.ndarray,
    last_date: pd.Timestamp,
    horizon: int,
    residual_std: float,
) -> pd.DataFrame:
    """Autoregressively forecast future daily cash inflows."""
    window = last_window_scaled.copy()
    preds_scaled = []

    for _ in range(horizon):
        pred = model.predict(window.reshape(1, len(window), 1), verbose=0)[0, 0]
        preds_scaled.append(pred)
        window = np.append(window[1:], pred)

    preds_actual = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    preds_actual = np.clip(preds_actual, 0.0, None)

    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.DataFrame(
        {
            "forecast_date": future_dates.date,
            "predicted_inflow": np.round(preds_actual, 2),
            "lower_bound": np.round(np.clip(preds_actual - 1.28 * residual_std, 0.0, None), 2),
            "upper_bound": np.round(preds_actual + 1.28 * residual_std, 2),
            "model_version": MODEL_VERSION,
        }
    )


def save_forecasts_to_mysql(forecast_df: pd.DataFrame) -> None:
    """Replace forecasts for current model_version in MySQL."""
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM cashflow_forecasts WHERE model_version = :mv"),
            {"mv": MODEL_VERSION},
        )
    forecast_df.to_sql(
        "cashflow_forecasts", con=engine, if_exists="append", index=False, method="multi"
    )


def main() -> None:
    series_df = load_daily_cashflow_series()
    values = series_df["actual_inflow"].values.reshape(-1, 1)

    split_idx = int(len(values) * 0.80)
    scaler = MinMaxScaler()
    scaler.fit(values[:split_idx])
    scaled_all = scaler.transform(values)

    X_all, y_all = create_sequences(scaled_all, LOOKBACK_DAYS)
    seq_split = split_idx - LOOKBACK_DAYS

    X_train, X_test = X_all[:seq_split], X_all[seq_split:]
    y_train, y_test = y_all[:seq_split], y_all[seq_split:]

    model = build_lstm_model(LOOKBACK_DAYS)
    early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0,
    )

    test_preds_scaled = model.predict(X_test, verbose=0)
    test_preds = np.clip(scaler.inverse_transform(test_preds_scaled).flatten(), 0.0, None)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    mae = float(mean_absolute_error(y_test_actual, test_preds))
    rmse = float(root_mean_squared_error(y_test_actual, test_preds))
    residual_std = float(np.std(y_test_actual - test_preds))

    print(f"Daily series length: {len(series_df)} days (Train seq: {len(X_train)}, Test seq: {len(X_test)})")
    print(f"Epochs trained: {len(history.history['loss'])}")
    print(f"LSTM Test MAE: ${mae:.2f} | Test RMSE: ${rmse:.2f}")

    # Forecast next 30 days from the most recent window
    last_window = scaled_all[-LOOKBACK_DAYS:, 0]
    forecast_df = forecast_future_days(
        model=model,
        scaler=scaler,
        last_window_scaled=last_window,
        last_date=series_df["cashflow_date"].max(),
        horizon=FORECAST_HORIZON,
        residual_std=residual_std,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODELS_DIR / "lstm_cashflow.keras")
    joblib.dump(scaler, MODELS_DIR / "lstm_scaler.joblib")

    dl_metrics = {
        "model": "LSTM (2-layer)",
        "lookback_days": LOOKBACK_DAYS,
        "forecast_horizon_days": FORECAST_HORIZON,
        "train_sequences": int(len(X_train)),
        "test_sequences": int(len(X_test)),
        "epochs_trained": len(history.history["loss"]),
        "test_mae": round(mae, 2),
        "test_rmse": round(rmse, 2),
        "projected_30d_total_inflow": round(float(forecast_df["predicted_inflow"].sum()), 2),
    }
    (MODELS_DIR / "dl_metrics.json").write_text(json.dumps(dl_metrics, indent=2), encoding="utf-8")

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    series_df.to_csv(DATA_PROCESSED_DIR / "daily_cashflow_history.csv", index=False)
    forecast_df.to_csv(DATA_PROCESSED_DIR / "cashflow_forecast.csv", index=False)
    save_forecasts_to_mysql(forecast_df)

    print(f"Projected 30-day total inflow: ${dl_metrics['projected_30d_total_inflow']:.2f}")
    print("Saved LSTM model, forecasts CSV, and 30 rows to MySQL 'cashflow_forecasts' table.")


if __name__ == "__main__":
    main()
