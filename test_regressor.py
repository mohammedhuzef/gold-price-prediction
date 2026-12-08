import pandas as pd
import numpy as np

from model_utils import RatioLinearRegressor

df = pd.read_csv("data/Gold Price (2013-2023).csv")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
df = df.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)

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

split_index = int(len(model_df) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
prev_test_prices = model_df["price_1_day_ago"].iloc[split_index:].values
actual_prices = model_df["Price"].iloc[split_index:].values

reg = RatioLinearRegressor().fit(X_train, y_train)
pred_ratios = reg.predict(X_test)
pred_prices = prev_test_prices * pred_ratios

mae = np.mean(np.abs(actual_prices - pred_prices))
rmse = np.sqrt(np.mean((actual_prices - pred_prices)**2))
mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100
dir_acc = np.mean(np.sign(pred_ratios - 1.0) == np.sign(y_test.values - 1.0)) * 100
r2 = 1 - (np.sum((actual_prices - pred_prices)**2) / np.sum((actual_prices - actual_prices.mean())**2))

print("=== Ridge Regularized RatioLinearRegressor Evaluation ===")
print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {mape:.3f}%")
print(f"Dir Accuracy: {dir_acc:.1f}%")
print(f"R²:   {r2:.4f}")
print(f"Intercept: {reg.intercept_:.6f}")
print("Coefficients:", dict(zip(FEATURES, reg.coef_)))

# Dynamic scenario testing:
# Scenario 1: Uptrend (prices rising over 1d, 2d, 7d)
up_input = pd.DataFrame([{"ratio_1_2": 1.015, "ratio_1_3": 1.025, "ratio_1_7": 1.050}])
up_ratio = reg.predict(up_input)[0]
print(f"\nUptrend scenario predicted ratio: {up_ratio:.6f} ({(up_ratio-1)*100:+.2f}%)")

# Scenario 2: Downtrend (prices falling over 1d, 2d, 7d)
down_input = pd.DataFrame([{"ratio_1_2": 0.985, "ratio_1_3": 0.975, "ratio_1_7": 0.950}])
down_ratio = reg.predict(down_input)[0]
print(f"Downtrend scenario predicted ratio: {down_ratio:.6f} ({(down_ratio-1)*100:+.2f}%)")
