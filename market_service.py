"""Market telemetry, historical data fetching, and ML inference service."""

from __future__ import annotations

import datetime
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

TROY_OUNCE_GRAMS = 31.1034768

DEFAULT_CITY_RATES: dict[str, dict[str, float]] = {
    "All India Benchmark (Live)": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Mumbai": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Delhi": {"24k_10g": 127900.0, "22k_10g": 117300.0},
    "Chennai": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Bangalore": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Hyderabad": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Kolkata": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Kerala": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Pune": {"24k_10g": 127800.0, "22k_10g": 117150.0},
    "Ahmedabad": {"24k_10g": 127850.0, "22k_10g": 117200.0},
    "Vadodara": {"24k_10g": 127850.0, "22k_10g": 117200.0},
}

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "gold_price_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[float, Any]] = {}


def _cache_get(key: str) -> Any | None:
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            _CACHE.pop(key, None)
            return None
        return value


def _cache_set(key: str, value: Any, ttl_seconds: int) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + ttl_seconds, value)


def clear_market_cache() -> None:
    """Invalidate all cached market feeds."""
    with _CACHE_LOCK:
        _CACHE.clear()


def load_model_and_metrics() -> tuple[Any, dict[str, Any] | None]:
    """Load the trained gold-price ratio model and optional holdout metrics."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        metrics = None
    return model, metrics


def fetch_live_market_overview(use_cache: bool = True) -> dict[str, Any]:
    """Fetch live real-time gold market telemetry and currency rates across India and global COMEX."""
    cache_key = "live_market_overview"
    if use_cache:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    live_data: dict[str, Any] = {
        "city_rates": {k: v.copy() for k, v in DEFAULT_CITY_RATES.items()},
        "benchmark_24k_10g": 127800.0,
        "benchmark_22k_10g": 117150.0,
        "today_pct_change": 0.0,
        "gold_usd": 3628.00,
        "gold_usd_pct_change": 0.0,
        "usd_inr": 92.90,
        "status": "Online (Live Feeds Active)",
        "source_label": "GoodReturns & COMEX Feeds",
    }

    # 1. Fetch live global COMEX spot futures and USD/INR exchange rate
    try:
        gc = yf.Ticker("GC=F")
        g_price = gc.fast_info.last_price
        g_prev = gc.fast_info.previous_close
        if not g_price:
            h = gc.history(period="5d")
            if not h.empty:
                g_price = float(h["Close"].iloc[-1])
                g_prev = float(h["Close"].iloc[-2]) if len(h) > 1 else g_price
        if g_price:
            live_data["gold_usd"] = float(g_price)
        if g_price and g_prev:
            live_data["gold_usd_pct_change"] = float(((g_price - g_prev) / g_prev) * 100.0)
    except Exception:
        pass

    try:
        inr_t = yf.Ticker("INR=X")
        p = inr_t.fast_info.last_price
        if not p:
            h = inr_t.history(period="5d")
            if not h.empty:
                p = float(h["Close"].iloc[-1])
        if p:
            live_data["usd_inr"] = float(p)
    except Exception:
        pass

    # 2. Fetch real-time Indian gold rates across cities
    scraped_success = False
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        r = requests.get("https://www.goodreturns.in/gold-rates/", headers=headers, timeout=8)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            tables = soup.find_all("table")
            found_cities: dict[str, dict[str, float]] = {}
            for table in tables:
                rows = table.find_all("tr")
                if not rows:
                    continue
                hdr = [c.get_text(strip=True) for c in rows[0].find_all(["td", "th"])]
                if "Gram" in hdr and "24K" in hdr and "22K" in hdr:
                    for row in rows[1:]:
                        cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        if cols and cols[0] == "10":
                            c24_raw = cols[1].split("(")[0].replace("₹", "").replace(",", "").strip()
                            c22_raw = cols[2].split("(")[0].replace("₹", "").replace(",", "").strip()
                            if c24_raw and c22_raw:
                                r24 = float(c24_raw)
                                r22 = float(c22_raw)
                                live_data["benchmark_24k_10g"] = r24
                                live_data["benchmark_22k_10g"] = r22
                                found_cities["All India Benchmark (Live)"] = {
                                    "24k_10g": r24,
                                    "22k_10g": r22,
                                }
                                m_shift = re.search(r"\(([-+]?[\d,.]+)\)", cols[1])
                                if m_shift:
                                    today_shift_num = float(m_shift.group(1).replace(",", ""))
                                    prev_val = r24 - today_shift_num
                                    if prev_val > 0:
                                        live_data["today_pct_change"] = (today_shift_num / prev_val) * 100.0
                elif "City" in hdr and "24K" in hdr and "22K" in hdr:
                    for row in rows[1:]:
                        cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        if len(cols) >= 3:
                            c_name = cols[0]
                            p24_raw = re.findall(r"[\d.]+", cols[1].split("(")[0].replace(",", ""))
                            p22_raw = re.findall(r"[\d.]+", cols[2].split("(")[0].replace(",", ""))
                            if p24_raw and p22_raw:
                                found_cities[c_name] = {
                                    "24k_10g": float(p24_raw[0]) * 10.0,
                                    "22k_10g": float(p22_raw[0]) * 10.0,
                                }

            if found_cities:
                live_data["city_rates"] = found_cities
                live_data["source_label"] = "GoodReturns Live Bullion Feeds"
                live_data["status"] = "Online (Live Feeds Active)"
                scraped_success = True
    except Exception:
        pass

    if not scraped_success:
        raw_inr_10g = (live_data["gold_usd"] / TROY_OUNCE_GRAMS) * live_data["usd_inr"] * 10.0
        dyn_24k = round(raw_inr_10g * 1.1794, -1)
        dyn_22k = round(dyn_24k * (22.0 / 24.0), -1)
        live_data["benchmark_24k_10g"] = dyn_24k
        live_data["benchmark_22k_10g"] = dyn_22k
        live_data["today_pct_change"] = live_data["gold_usd_pct_change"]
        live_data["source_label"] = "Dynamic COMEX-to-INR Spot Calibration"
        live_data["status"] = "Online (COMEX Spot Conversion)"
        for k in live_data["city_rates"]:
            live_data["city_rates"][k] = {"24k_10g": dyn_24k, "22k_10g": dyn_22k}

    _cache_set(cache_key, live_data, ttl_seconds=60)
    return live_data


def fetch_market_data(ticker_symbol: str, period: str, interval: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch and standardize market data with robust MultiIndex and timezone handling."""
    cache_key = f"market_data:{ticker_symbol}:{period}:{interval}"
    if use_cache:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached.copy()

    data = pd.DataFrame()
    try:
        data = yf.download(ticker_symbol, period=period, interval=interval, progress=False)
    except Exception:
        pass

    if data is None or data.empty:
        try:
            data = yf.Ticker(ticker_symbol).history(period=period, interval=interval)
        except Exception:
            return pd.DataFrame()

    if data is None or data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        if ticker_symbol in data.columns.get_level_values(-1):
            df = data.xs(ticker_symbol, level=-1, axis=1).dropna(subset=["Close"])
        elif ticker_symbol in data.columns.get_level_values(0):
            df = data[ticker_symbol].dropna(subset=["Close"])
        else:
            df = data.droplevel(1, axis=1).dropna(subset=["Close"])
    else:
        df = data.dropna(subset=["Close"])

    if df.empty:
        return pd.DataFrame()

    dt_series = pd.to_datetime(df.index)
    if getattr(dt_series, "tz", None) is not None:
        try:
            dt_series = dt_series.tz_convert(None)
        except Exception:
            dt_series = dt_series.tz_localize(None)

    clean_df = pd.DataFrame({
        "Datetime": dt_series,
        "Open": df["Open"].astype(float).values,
        "High": df["High"].astype(float).values,
        "Low": df["Low"].astype(float).values,
        "Close": df["Close"].astype(float).values,
        "Volume": df["Volume"].astype(float).values if "Volume" in df.columns else np.zeros(len(df)),
    }).sort_values("Datetime").reset_index(drop=True)

    _cache_set(cache_key, clean_df, ttl_seconds=180)
    return clean_df.copy()


def load_local_market_data() -> pd.DataFrame:
    """Provide a usable fallback when the live Yahoo Finance feed is unavailable."""
    cached = _cache_get("local_market_data")
    if cached is not None:
        return cached.copy()

    data_files = sorted((BASE_DIR / "data").glob("*.csv"))
    if not data_files:
        return pd.DataFrame()

    source = pd.read_csv(data_files[0])
    required_columns = {"Date", "Price", "Open", "High", "Low"}
    if not required_columns.issubset(source.columns):
        return pd.DataFrame()

    local_df = pd.DataFrame({
        "Datetime": pd.to_datetime(source["Date"], errors="coerce"),
        "Open": pd.to_numeric(source["Open"].astype(str).str.replace(",", "", regex=False), errors="coerce"),
        "High": pd.to_numeric(source["High"].astype(str).str.replace(",", "", regex=False), errors="coerce"),
        "Low": pd.to_numeric(source["Low"].astype(str).str.replace(",", "", regex=False), errors="coerce"),
        "Close": pd.to_numeric(source["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce"),
    })
    cleaned = local_df.dropna().sort_values("Datetime").reset_index(drop=True)
    _cache_set("local_market_data", cleaned, ttl_seconds=600)
    return cleaned.copy()


def get_daily_dataframe(use_cache: bool = True) -> tuple[pd.DataFrame, bool]:
    """Return daily OHLC market DataFrame and whether local CSV fallback was used."""
    df_daily = fetch_market_data("GC=F", period="2mo", interval="1d", use_cache=use_cache)
    if df_daily.empty or len(df_daily) < 8:
        df_local = load_local_market_data()
        return df_local, True
    return df_daily, False


def compute_daily_forecast(model: Any, df_daily: pd.DataFrame) -> dict[str, Any]:
    """Compute momentum lag ratios and next-day multiplier from daily closes."""
    if df_daily.empty or len(df_daily) < 8:
        raise ValueError("Insufficient market data (need at least 8 daily observations).")

    closes = df_daily["Close"].to_numpy(dtype=float)
    d_today = closes[-1]
    d_1 = closes[-2]
    d_2 = closes[-3]
    d_6 = closes[-7]

    r12 = float(d_today / d_1) if d_1 > 0 else 1.0
    r13 = float(d_today / d_2) if d_2 > 0 else 1.0
    r17 = float(d_today / d_6) if d_6 > 0 else 1.0

    features = pd.DataFrame([{"ratio_1_2": r12, "ratio_1_3": r13, "ratio_1_7": r17}])
    predicted_ratio = float(model.predict(features)[0])

    latest_market_date = df_daily["Datetime"].iloc[-1].date()
    next_trading_day = (pd.Timestamp(latest_market_date) + pd.offsets.BDay(1)).date()

    return {
        "r12": r12,
        "r13": r13,
        "r17": r17,
        "predicted_ratio": predicted_ratio,
        "latest_close_usd": float(d_today),
        "latest_market_date": latest_market_date.isoformat(),
        "next_trading_day": next_trading_day.isoformat(),
        "today_str": latest_market_date.strftime("%d %b %Y"),
        "next_day_str": next_trading_day.strftime("%d %b %Y"),
    }


TIMEFRAME_MAP: dict[str, tuple[str, str, datetime.timedelta]] = {
    "15m": ("1mo", "15m", datetime.timedelta(minutes=15)),
    "1h": ("1mo", "1h", datetime.timedelta(hours=1)),
    "4h": ("1mo", "4h", datetime.timedelta(hours=4)),
    "1d": ("2mo", "1d", datetime.timedelta(days=1)),
}


def build_chart_payload(model: Any, timeframe: str = "1d", use_cache: bool = True) -> dict[str, Any]:
    """Build raw OHLC + in-sample ML tracking series + next-step projection for the selected timeframe."""
    tf = timeframe if timeframe in TIMEFRAME_MAP else "1d"
    period, interval, step_delta = TIMEFRAME_MAP[tf]

    df_daily, daily_fallback = get_daily_dataframe(use_cache=use_cache)
    if df_daily.empty or len(df_daily) < 8:
        raise ValueError("Market data is unavailable. Add a valid CSV file in the data folder.")

    forecast_meta = compute_daily_forecast(model, df_daily)
    fallback_used = daily_fallback

    if tf == "1d":
        df_raw = df_daily.copy()
    else:
        df_raw = fetch_market_data("GC=F", period=period, interval=interval, use_cache=use_cache)
        if df_raw.empty or len(df_raw) < 8:
            df_raw = df_daily.copy()
            fallback_used = True
            tf = "1d"
            step_delta = TIMEFRAME_MAP["1d"][2]

    work = df_raw[["Datetime", "Open", "High", "Low", "Close"]].copy()
    work["p1"] = work["Close"].shift(1)
    work["p2"] = work["Close"].shift(2)
    work["p3"] = work["Close"].shift(3)
    work["p7"] = work["Close"].shift(7)

    work["ratio_1_2"] = work["p1"] / work["p2"]
    work["ratio_1_3"] = work["p1"] / work["p3"]
    work["ratio_1_7"] = work["p1"] / work["p7"]

    features = ["ratio_1_2", "ratio_1_3", "ratio_1_7"]
    work["pred_close"] = np.nan
    valid_idx = work.dropna(subset=features).index
    if not valid_idx.empty:
        try:
            pred_ratios = model.predict(work.loc[valid_idx, features])
            work.loc[valid_idx, "pred_close"] = work.loc[valid_idx, "p1"] * pred_ratios
        except Exception:
            pass

    last_dt = work["Datetime"].iloc[-1]
    last_close = float(work["Close"].iloc[-1])
    if tf == "1d":
        future_dt = pd.Timestamp(forecast_meta["next_trading_day"])
        target_label = f"Forecast Target ({forecast_meta['next_day_str']})"
    else:
        future_dt = last_dt + step_delta
        target_label = f"Next Step ({future_dt.strftime('%d %b %H:%M')})"

    future_close = last_close * forecast_meta["predicted_ratio"]

    timestamps = [
        dt.strftime("%Y-%m-%d") if tf == "1d" else dt.strftime("%Y-%m-%d %H:%M")
        for dt in work["Datetime"]
    ]
    future_dt_str = (
        future_dt.strftime("%Y-%m-%d") if tf == "1d" else future_dt.strftime("%Y-%m-%d %H:%M")
    )

    return {
        "timeframe": tf,
        "fallback_used": fallback_used,
        "latest_close_raw": last_close,
        "predicted_ratio": forecast_meta["predicted_ratio"],
        "today_str": forecast_meta["today_str"],
        "next_day_str": forecast_meta["next_day_str"],
        "target_label": target_label,
        "future_dt": future_dt_str,
        "future_close_raw": float(future_close),
        "timestamps": timestamps,
        "open": [float(x) for x in work["Open"]],
        "high": [float(x) for x in work["High"]],
        "low": [float(x) for x in work["Low"]],
        "close": [float(x) for x in work["Close"]],
        "predicted": [None if pd.isna(x) else float(x) for x in work["pred_close"]],
    }
