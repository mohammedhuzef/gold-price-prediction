import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor, BayesianRidge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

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

models = {
    "Ridge_1": Ridge(alpha=1.0),
    "Ridge_10": Ridge(alpha=10.0),
    "BayesianRidge": BayesianRidge(),
    "ElasticNet": ElasticNet(alpha=0.0001, l1_ratio=0.5),
    "GBR_fast": GradientBoostingRegressor(n_estimators=30, max_depth=2, random_state=42),
}

for name, m in models.items():
    m.fit(X_train, y_train)
    pred_ratios = m.predict(X_test)
    pred_prices = prev_test_prices * pred_ratios
    mae = mean_absolute_error(actual_prices, pred_prices)
    rmse = np.sqrt(np.mean((actual_prices - pred_prices)**2))
    mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100
    dir_acc = np.mean(np.sign(pred_ratios - 1.0) == np.sign(y_test.values - 1.0)) * 100
    r2 = r2_score(actual_prices, pred_prices)
    print(f"{name:15s} | MAPE: {mape:.3f}% | MAE: ${mae:.2f} | RMSE: ${rmse:.2f} | DirAcc: {dir_acc:.1f}% | R2: {r2:.4f}")
