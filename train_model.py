"""Train and evaluate the next-day Indian gold-price prediction model (₹ INR / 10g).

Run from the project directory:
    python train_model.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from sklearn.model_selection import TimeSeriesSplit

from model_utils import RatioLinearRegressor

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "gold_price_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
INDIAN_CSV_PATH = DATA_DIR / "Indian_Gold_INR_Daily.csv"
LEGACY_CSV_PATH = DATA_DIR / "Gold Price (2013-2023).csv"

TROY_OUNCE_GRAMS = 31.1034768
DEFAULT_PARITY_FACTOR = 1.1671


def fetch_goodreturns_24k_10g() -> float | None:
    """Fetch live All-India 24K 10g benchmark from GoodReturns to calibrate Indian parity."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get("https://www.goodreturns.in/gold-rates/", headers=headers, timeout=10)
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")
        for table in soup.find_all("table"):
            rows = table.find_all("tr")
            if not rows:
                continue
            hdr = [c.get_text(strip=True) for c in rows[0].find_all(["td", "th"])]
            if "Gram" in hdr and "24K" in hdr:
                for row in rows[1:]:
                    cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                    if cols and cols[0] == "10":
                        raw = re.sub(r"[^\d.]", "", cols[1].split("(")[0])
                        if raw:
                            return float(raw)
    except Exception:
        return None
    return None


def _clean_yf(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        if symbol in df.columns.get_level_values(-1):
            df = df.xs(symbol, level=-1, axis=1)
        elif symbol in df.columns.get_level_values(0):
            df = df[symbol]
        else:
            df = df.droplevel(1, axis=1)
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = df[["Open", "High", "Low", "Close"]].copy()
    out.index = idx.normalize()
    return out.dropna(subset=["Close"]).sort_index()


def build_indian_dataset() -> tuple[pd.DataFrame, float]:
    """Build real-world daily Indian 24K Gold (₹ per 10g) OHLC dataset from COMEX + USD/INR + India parity."""
    gc_raw = yf.download("GC=F", start="2013-01-01", progress=False)
    inr_raw = yf.download("INR=X", start="2013-01-01", progress=False)

    gc = _clean_yf(gc_raw, "GC=F")
    inr = _clean_yf(inr_raw, "INR=X")

    if not gc.empty and not inr.empty:
        merged = gc.join(inr[["Close"]].rename(columns={"Close": "USD_INR"}), how="left").sort_index()
        merged["USD_INR"] = merged["USD_INR"].ffill().bfill()
        merged = merged.dropna(subset=["Close", "USD_INR"])

        latest_raw_inr = (float(merged["Close"].iloc[-1]) / TROY_OUNCE_GRAMS) * float(merged["USD_INR"].iloc[-1]) * 10.0
        live_gr_24k = fetch_goodreturns_24k_10g()
        if live_gr_24k and latest_raw_inr > 0:
            parity_factor = live_gr_24k / latest_raw_inr
            parity_factor = float(np.clip(parity_factor, 1.05, 1.35))
        else:
            parity_factor = DEFAULT_PARITY_FACTOR

        scale = (merged["USD_INR"] / TROY_OUNCE_GRAMS) * 10.0 * parity_factor
        indian_df = pd.DataFrame({
            "Date": merged.index,
            "Price": merged["Close"] * scale,
            "Open": merged["Open"] * scale,
            "High": merged["High"] * scale,
            "Low": merged["Low"] * scale,
            "Gold_USD": merged["Close"],
            "USD_INR": merged["USD_INR"],
        }).reset_index(drop=True)

        DATA_DIR.mkdir(exist_ok=True)
        indian_df.to_csv(INDIAN_CSV_PATH, index=False)
        print(
            f"Built real-world Indian INR dataset ({len(indian_df)} trading days, "
            f"{indian_df['Date'].min().date()} to {indian_df['Date'].max().date()}, "
            f"India parity factor={parity_factor:.4f})."
        )
        return indian_df, parity_factor

    if INDIAN_CSV_PATH.exists():
        cached = pd.read_csv(INDIAN_CSV_PATH)
        cached["Date"] = pd.to_datetime(cached["Date"], errors="coerce")
        return cached.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True), DEFAULT_PARITY_FACTOR

    if LEGACY_CSV_PATH.exists():
        legacy = pd.read_csv(LEGACY_CSV_PATH)
        legacy["Date"] = pd.to_datetime(legacy["Date"], errors="coerce")
        legacy["Price"] = pd.to_numeric(legacy["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
        legacy = legacy.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)
        return legacy[["Date", "Price"]], DEFAULT_PARITY_FACTOR

    raise FileNotFoundError("No historical dataset found and live market download failed.")


def select_best_params(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[float, float]:
    """Select (alpha, gbr_weight) via chronological TimeSeriesSplit CV on ratio RMSE."""
    candidates = [
        (500.0, 0.0),
        (1000.0, 0.0),
        (500.0, 0.50),
        (500.0, 0.65),
        (500.0, 0.70),
    ]
    tscv = TimeSeriesSplit(n_splits=5)
    best_params = (500.0, 0.50)
    best_mse = float("inf")

    for alpha, gbr_w in candidates:
        fold_mses = []
        for tr_idx, val_idx in tscv.split(x_train):
            reg = RatioLinearRegressor(alpha=alpha, standardize=True, gbr_weight=gbr_w).fit(
                x_train.iloc[tr_idx], y_train.iloc[tr_idx]
            )
            preds = reg.predict(x_train.iloc[val_idx])
            mse = float(np.mean((y_train.iloc[val_idx].to_numpy() - preds) ** 2))
            fold_mses.append(mse)
        mean_mse = float(np.mean(fold_mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_params = (alpha, gbr_w)

    return best_params


def main() -> None:
    df, parity_factor = build_indian_dataset()

    df["price_1_day_ago"] = df["Price"].shift(1)
    df["price_2_days_ago"] = df["Price"].shift(2)
    df["price_3_days_ago"] = df["Price"].shift(3)
    df["price_7_days_ago"] = df["Price"].shift(7)

    df["ratio_1_2"] = df["price_1_day_ago"] / df["price_2_days_ago"]
    df["ratio_1_3"] = df["price_1_day_ago"] / df["price_3_days_ago"]
    df["ratio_1_7"] = df["price_1_day_ago"] / df["price_7_days_ago"]
    df["target_ratio"] = df["Price"] / df["price_1_day_ago"]

    features = ["ratio_1_2", "ratio_1_3", "ratio_1_7"]
    model_df = df.dropna(subset=features + ["target_ratio"]).copy().reset_index(drop=True)

    x = model_df[features]
    y = model_df["target_ratio"]

    split_index = int(len(model_df) * 0.80)
    x_train, x_test = x.iloc[:split_index], x.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    best_alpha, best_gbr_weight = select_best_params(x_train, y_train)
    model = RatioLinearRegressor(
        alpha=best_alpha, standardize=True, gbr_weight=best_gbr_weight
    ).fit(x_train, y_train)

    predicted_ratios = model.predict(x_test)
    previous_prices = model_df["price_1_day_ago"].iloc[split_index:].to_numpy()
    predicted_prices = previous_prices * predicted_ratios
    actual_prices = model_df["Price"].iloc[split_index:].to_numpy()

    mae = float(np.mean(np.abs(actual_prices - predicted_prices)))
    rmse = float(np.sqrt(np.mean((actual_prices - predicted_prices) ** 2)))
    mape = float(np.mean(np.abs((actual_prices - predicted_prices) / actual_prices)) * 100.0)
    r2 = float(
        1.0 - (np.sum((actual_prices - predicted_prices) ** 2) / np.sum((actual_prices - actual_prices.mean()) ** 2))
    )
    directional_accuracy = float(
        np.mean(np.sign(predicted_ratios - 1.0) == np.sign(y_test.to_numpy() - 1.0)) * 100.0
    )

    print("\nModel: Hybrid Indian Momentum Ratio Regressor (Ridge + GBR, ₹ INR / 10g 24K)")
    print(f"Selected params (TimeSeriesSplit CV): alpha={best_alpha}, gbr_weight={best_gbr_weight}")
    print(f"Total observations: {len(model_df)} (Train: {len(x_train)}, Test: {len(x_test)})")
    print(f"MAE:  ₹{mae:,.2f} per 10g (24K)")
    print(f"RMSE: ₹{rmse:,.2f} per 10g (24K)")
    print(f"MAPE: {mape:.3f}% (lower is better)")
    print(f"R²:   {r2:.4f}")
    print(f"Directional accuracy: {directional_accuracy:.1f}%")
    print(f"Intercept: {model.intercept_:.6f} | Coefs: {dict(zip(features, np.round(model.coef_, 6)))}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "model_name": "Hybrid Indian Momentum Ratio Regressor (Ridge + GBR)",
        "currency": "INR",
        "unit": "₹ per 10g (24K)",
        "dataset_source": "COMEX GC=F × USD/INR (INR=X) + GoodReturns India Parity",
        "date_range": f"{model_df['Date'].min().strftime('%Y-%m-%d')} to {model_df['Date'].max().strftime('%Y-%m-%d')}",
        "total_observations": int(len(model_df)),
        "train_observations": int(len(x_train)),
        "test_observations": int(len(y_test)),
        "alpha": float(best_alpha),
        "gbr_weight": float(best_gbr_weight),
        "india_parity_factor": round(parity_factor, 4),
        "mape_percent": round(mape, 3),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "directional_accuracy_percent": round(directional_accuracy, 1),
        "intercept": round(model.intercept_, 6),
        "coefficients": {k: round(float(v), 6) for k, v in zip(features, model.coef_)},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Metrics saved: {METRICS_PATH}")


if __name__ == "__main__":
    main()
