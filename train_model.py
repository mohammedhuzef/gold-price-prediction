"""Train and evaluate the next-day gold-price prediction model.

Run from the project directory:
    python train_model.py
"""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from model_utils import RatioLinearRegressor

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "gold_price_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

# 1. Load historical dataset
csv_files = list(DATA_DIR.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError("data folder mein CSV file nahi mili.")

df = pd.read_csv(csv_files[0])
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
df = df.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)
last_csv_date = df["Date"].max()

# 2. Augment with recent live market data from yfinance
try:
    ticker = yf.Ticker("GC=F")
    hist = ticker.history(period="5y")
    if not hist.empty:
        hist_df = pd.DataFrame({
            "Date": pd.to_datetime(hist.index).tz_localize(None),
            "Price": hist["Close"].astype(float).values
        }).dropna(subset=["Date", "Price"]).sort_values("Date")
        recent_data = hist_df[hist_df["Date"] > last_csv_date]
        if not recent_data.empty:
            df = pd.concat([df[["Date", "Price"]], recent_data[["Date", "Price"]]], ignore_index=True)
            df = df.sort_values("Date").reset_index(drop=True)
            print(f"Appended {len(recent_data)} recent trading days from live market feed.")
except Exception as e:
    print(f"Note: Could not fetch additional recent live feed ({e}), using CSV dataset.")

# 3. Create momentum ratio features
df["price_1_day_ago"] = df["Price"].shift(1)
df["price_2_days_ago"] = df["Price"].shift(2)
df["price_3_days_ago"] = df["Price"].shift(3)
df["price_7_days_ago"] = df["Price"].shift(7)

df["ratio_1_2"] = df["price_1_day_ago"] / df["price_2_days_ago"]
df["ratio_1_3"] = df["price_1_day_ago"] / df["price_3_days_ago"]
df["ratio_1_7"] = df["price_1_day_ago"] / df["price_7_days_ago"]
df["target_ratio"] = df["Price"] / df["price_1_day_ago"]

FEATURES = ["ratio_1_2", "ratio_1_3", "ratio_1_7"]
model_df = df.dropna(subset=FEATURES + ["target_ratio"]).copy().reset_index(drop=True)

X = model_df[FEATURES]
y = model_df["target_ratio"]

# Chronological 80/20 train/test split
split_index = int(len(model_df) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Train regularized model
model = RatioLinearRegressor(alpha=1.0).fit(X_train, y_train)

# Evaluate on untouched holdout test set
predicted_ratios = model.predict(X_test)
previous_prices = model_df["price_1_day_ago"].iloc[split_index:].to_numpy()
predicted_prices = previous_prices * predicted_ratios
actual_prices = model_df["Price"].iloc[split_index:].to_numpy()

mae = float(np.mean(np.abs(actual_prices - predicted_prices)))
rmse = float(np.sqrt(np.mean((actual_prices - predicted_prices) ** 2)))
mape = float(np.mean(np.abs((actual_prices - predicted_prices) / actual_prices)) * 100.0)
r2 = float(1.0 - (np.sum((actual_prices - predicted_prices) ** 2) / np.sum((actual_prices - actual_prices.mean()) ** 2)))
directional_accuracy = float(np.mean(
    np.sign(predicted_ratios - 1.0) == np.sign(y_test.to_numpy() - 1.0)
) * 100.0)

print(f"\nModel: Dynamic Momentum Ratio Regressor")
print(f"Total observations: {len(model_df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"MAE:  ${mae:,.2f} per troy ounce")
print(f"RMSE: ${rmse:,.2f} per troy ounce")
print(f"MAPE: {mape:.2f}%  (lower is better)")
print(f"R²:   {r2:.4f}  (closer to 1 is better)")
print(f"Directional accuracy: {directional_accuracy:.1f}%")

MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)

metrics = {
    "model_name": "Dynamic Momentum Ratio Regressor",
    "test_observations": int(len(y_test)),
    "mape_percent": round(mape, 3),
    "mae": round(mae, 2),
    "rmse": round(rmse, 2),
    "r2": round(r2, 4),
    "directional_accuracy_percent": round(directional_accuracy, 1),
    "intercept": round(model.intercept_, 6),
    "coefficients": {k: round(float(v), 6) for k, v in zip(FEATURES, model.coef_)},
}
METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"\nModel saved: {MODEL_PATH}")
print(f"Metrics saved: {METRICS_PATH}")
