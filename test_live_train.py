import yfinance as yf
import pandas as pd
import numpy as np

class RatioLinearRegressor:
    def fit(self, features: pd.DataFrame, target: pd.Series):
        self.feature_names_in_ = list(features.columns)
        x_values = features.to_numpy(dtype=float)
        design_matrix = np.column_stack([np.ones(len(x_values)), x_values])
        n_features = design_matrix.shape[1]
        reg_matrix = np.eye(n_features)
        reg_matrix[0, 0] = 0.0
        alpha = 1.0
        lhs = design_matrix.T @ design_matrix + alpha * reg_matrix
        rhs = design_matrix.T @ target.to_numpy(dtype=float)
        parameters = np.linalg.solve(lhs, rhs)
        self.intercept_ = float(parameters[0])
        self.coef_ = parameters[1:]
        self.mean_ratio_ = float(np.mean(target.to_numpy(dtype=float)))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        missing_features = set(self.feature_names_in_) - set(features.columns)
        if missing_features:
            raise ValueError(f"Missing model features: {', '.join(sorted(missing_features))}")
        x_values = features[self.feature_names_in_].to_numpy(dtype=float)
        return self.intercept_ + x_values @ self.coef_

hist = yf.Ticker("GC=F").history(period="10y")
df = pd.DataFrame({
    "Date": pd.to_datetime(hist.index).tz_localize(None),
    "Price": hist["Close"].astype(float).values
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

reg = RatioLinearRegressor().fit(X_train, y_train)
pred_ratios = reg.predict(X_test)
pred_prices = prev_test_prices * pred_ratios

mae = np.mean(np.abs(actual_prices - pred_prices))
rmse = np.sqrt(np.mean((actual_prices - pred_prices)**2))
mape = np.mean(np.abs((actual_prices - pred_prices) / actual_prices)) * 100
dir_acc = np.mean(np.sign(pred_ratios - 1.0) == np.sign(y_test.values - 1.0)) * 100
r2 = 1 - (np.sum((actual_prices - pred_prices)**2) / np.sum((actual_prices - actual_prices.mean())**2))

print("=== 10-Year Live Gold Market Trained Model ===")
print(f"Total Rows: {len(model_df)} (Train: {len(X_train)}, Test: {len(X_test)})")
print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"MAPE: {mape:.3f}%")
print(f"Dir Accuracy: {dir_acc:.1f}%")
print(f"R²:   {r2:.4f}")
print(f"Intercept: {reg.intercept_:.6f}")
print("Coefficients:", dict(zip(FEATURES, reg.coef_)))
