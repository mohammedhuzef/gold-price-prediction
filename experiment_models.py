import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# 1. Fetch data
df_yf = yf.download("GC=F", start="2013-01-01", progress=False)
if isinstance(df_yf.columns, pd.MultiIndex):
    df_yf = df_yf.xs("GC=F", level=-1, axis=1)

df = pd.DataFrame({
    "Date": df_yf.index,
    "Price": df_yf["Close"].values
}).dropna().sort_values("Date").reset_index(drop=True)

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
    "HuberRegressor": HuberRegressor(max_iter=1000),
    "Ridge": Ridge(alpha=1.0),
    "LinearRegression": LinearRegression(),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    "Ensemble": VotingRegressor([
        ("ridge", Ridge(alpha=10.0)),
        ("huber", HuberRegressor(max_iter=1000)),
        ("gbr", GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=42))
    ])
}

print(f"Dataset total: {len(model_df)}, Train: {len(X_train)}, Test: {len(X_test)}")
for name, m in models.items():
    m.fit(X_train, y_train)
    pred_ratios = m.predict(X_test)
    pred_prices = prev_test_prices * pred_ratios
    mae = mean_absolute_error(actual_prices, pred_prices)
    mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100
    dir_acc = np.mean(np.sign(pred_ratios - 1.0) == np.sign(y_test.values - 1.0)) * 100
    r2 = r2_score(actual_prices, pred_prices)
    print(f"{name:18s} | MAPE: {mape:.3f}% | MAE: ${mae:.2f} | DirAcc: {dir_acc:.1f}% | R2: {r2:.4f}")
