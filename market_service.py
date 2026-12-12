"""Market telemetry, real-world Indian INR gold data fetching, and ML inference service."""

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
DEFAULT_PARITY_FACTOR = 1.1764

DEFAULT_CITY_RATES: dict[str, dict[str, float]] = {
    "All India Benchmark (Live)": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Chennai": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Mumbai": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Delhi": {"24k_10g": 132150.0, "22k_10g": 121150.0},
    "Kolkata": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Bangalore": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Hyderabad": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Kerala": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Pune": {"24k_10g": 132000.0, "22k_10g": 121000.0},
    "Vadodara": {"24k_10g": 132050.0, "22k_10g": 121050.0},
    "Ahmedabad": {"24k_10g": 132050.0, "22k_10g": 121050.0},
}

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INDIAN_CSV_PATH = DATA_DIR / "Indian_Gold_INR_Daily.csv"
LEGACY_CSV_PATH = DATA_DIR / "Gold Price (2013-2023).csv"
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


def _parse_price_and_shift(cell_text: str) -> tuple[float | None, float]:
    """Parse GoodReturns cell strings like '₹13,200(+485)' or '₹1,32,000' into (value, shift)."""
    base_part = cell_text.split("(")[0]
    cleaned = re.sub(r"[^\d.]", "", base_part)
    price = float(cleaned) if cleaned else None
    shift = 0.0
    m_shift = re.search(r"\(([-+]?[\d,.]+)\)", cell_text)
    if m_shift:
        raw_shift = m_shift.group(1).replace(",", "")
        try:
            shift = float(raw_shift)
        except ValueError:
            shift = 0.0
    return price, shift


def fetch_live_market_overview(use_cache: bool = True) -> dict[str, Any]:
    """Fetch live real-time Indian bullion telemetry, 10-day retail ledger, COMEX spot, and USD/INR."""
    cache_key = "live_market_overview"
    if use_cache:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    live_data: dict[str, Any] = {
        "city_rates": {k: v.copy() for k, v in DEFAULT_CITY_RATES.items()},
        "benchmark_24k_10g": 132000.0,
        "benchmark_22k_10g": 121000.0,
        "today_pct_change": 0.0,
        "today_shift_10g": 0.0,
        "last_active_pct_change": 0.0,
        "last_active_shift_10g": 0.0,
        "last_active_date": "",
        "retail_history_10d": [],
        "gold_usd": 3783.30,
        "gold_usd_pct_change": 0.0,
        "usd_inr": 92.25,
        "india_parity_factor": DEFAULT_PARITY_FACTOR,
        "india_parity_pct": round((DEFAULT_PARITY_FACTOR - 1.0) * 100.0, 2),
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

    # 2. Fetch real-time Indian gold rates across cities + 10-day retail ledger from GoodReturns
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
            retail_history: list[dict[str, Any]] = []

            for table in tables:
                rows = table.find_all("tr")
                if not rows:
                    continue
                hdr = [c.get_text(strip=True) for c in rows[0].find_all(["td", "th"])]

                if "Gram" in hdr and "24K" in hdr and "22K" in hdr:
                    for row in rows[1:]:
                        cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        if cols and cols[0] == "10":
                            r24, shift24_10g = _parse_price_and_shift(cols[1])
                            r22, _ = _parse_price_and_shift(cols[2])
                            if r24 and r22:
                                live_data["benchmark_24k_10g"] = r24
                                live_data["benchmark_22k_10g"] = r22
                                found_cities["All India Benchmark (Live)"] = {
                                    "24k_10g": r24,
                                    "22k_10g": r22,
                                }
                                if shift24_10g != 0.0 and (r24 - shift24_10g) > 0:
                                    live_data["today_shift_10g"] = shift24_10g
                                    live_data["today_pct_change"] = (shift24_10g / (r24 - shift24_10g)) * 100.0

                elif "City" in hdr and "24K" in hdr and "22K" in hdr:
                    for row in rows[1:]:
                        cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        if len(cols) >= 3:
                            c_name = cols[0]
                            p24_1g, _ = _parse_price_and_shift(cols[1])
                            p22_1g, _ = _parse_price_and_shift(cols[2])
                            if p24_1g and p22_1g:
                                found_cities[c_name] = {
                                    "24k_10g": p24_1g * 10.0,
                                    "22k_10g": p22_1g * 10.0,
                                }

                elif "Date" in hdr and "24K" in hdr and "22K" in hdr:
                    for row in rows[1:]:
                        cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
                        if len(cols) >= 3:
                            date_str = cols[0]
                            p24_1g, shift24_1g = _parse_price_and_shift(cols[1])
                            p22_1g, shift22_1g = _parse_price_and_shift(cols[2])
                            if p24_1g and p22_1g:
                                r24_10g = p24_1g * 10.0
                                r22_10g = p22_1g * 10.0
                                shift24_10g = shift24_1g * 10.0
                                prev24_10g = r24_10g - shift24_10g
                                pct = (shift24_10g / prev24_10g) * 100.0 if prev24_10g > 0 else 0.0
                                retail_history.append({
                                    "date": date_str,
                                    "rate_24k_10g": r24_10g,
                                    "rate_22k_10g": r22_10g,
                                    "shift_24k_10g": shift24_10g,
                                    "shift_22k_10g": shift22_1g * 10.0,
                                    "pct_change": pct,
                                })

            if retail_history:
                live_data["retail_history_10d"] = retail_history
                latest_row = retail_history[0]
                try:
                    parsed_dt = pd.to_datetime(latest_row["date"], errors="coerce")
                    if pd.notna(parsed_dt):
                        live_data["retail_latest_date"] = parsed_dt.date().isoformat()
                        live_data["retail_latest_str"] = parsed_dt.strftime("%d %b %Y")
                except Exception:
                    pass
                if live_data["today_pct_change"] == 0.0:
                    live_data["today_shift_10g"] = latest_row["shift_24k_10g"]
                    live_data["today_pct_change"] = latest_row["pct_change"]
                active_row = next((x for x in retail_history if abs(x["shift_24k_10g"]) > 0), latest_row)
                live_data["last_active_shift_10g"] = active_row["shift_24k_10g"]
                live_data["last_active_pct_change"] = active_row["pct_change"]
                live_data["last_active_date"] = active_row["date"]

            if found_cities:
                live_data["city_rates"] = found_cities
                live_data["source_label"] = "GoodReturns Live Bullion & COMEX/INR"
                live_data["status"] = "Online (Live Indian Feeds Active)"
                scraped_success = True
    except Exception:
        pass

    if not scraped_success:
        raw_inr_10g = (live_data["gold_usd"] / TROY_OUNCE_GRAMS) * live_data["usd_inr"] * 10.0
        dyn_24k = round(raw_inr_10g * DEFAULT_PARITY_FACTOR, -1)
        dyn_22k = round(dyn_24k * (22.0 / 24.0), -1)
        live_data["benchmark_24k_10g"] = dyn_24k
        live_data["benchmark_22k_10g"] = dyn_22k
        live_data["today_pct_change"] = live_data["gold_usd_pct_change"]
        live_data["today_shift_10g"] = dyn_24k * (live_data["gold_usd_pct_change"] / 100.0)
        live_data["last_active_pct_change"] = live_data["gold_usd_pct_change"]
        live_data["last_active_shift_10g"] = live_data["today_shift_10g"]
        live_data["source_label"] = "Dynamic COMEX × USD/INR Calibration"
        live_data["status"] = "Online (COMEX-INR Spot Conversion)"
        for k in live_data["city_rates"]:
            live_data["city_rates"][k] = {"24k_10g": dyn_24k, "22k_10g": dyn_22k}

    # Compute live Indian duty + GST + local bullion parity multiplier
    raw_inr_spot_10g = (live_data["gold_usd"] / TROY_OUNCE_GRAMS) * live_data["usd_inr"] * 10.0
    if raw_inr_spot_10g > 0:
        parity = live_data["benchmark_24k_10g"] / raw_inr_spot_10g
        parity = float(np.clip(parity, 1.02, 1.40))
        live_data["india_parity_factor"] = round(parity, 4)
        live_data["india_parity_pct"] = round((parity - 1.0) * 100.0, 2)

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
    """Provide a real-world Indian INR fallback dataset when live feeds are unavailable."""
    cached = _cache_get("local_market_data")
    if cached is not None:
        return cached.copy()

    target_csv = INDIAN_CSV_PATH if INDIAN_CSV_PATH.exists() else LEGACY_CSV_PATH
    if not target_csv.exists():
        data_files = sorted(DATA_DIR.glob("*.csv"))
        if not data_files:
            return pd.DataFrame()
        target_csv = data_files[0]

    source = pd.read_csv(target_csv)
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
    if "USD_INR" in source.columns:
        local_df["USD_INR"] = pd.to_numeric(source["USD_INR"], errors="coerce")
    if "Gold_USD" in source.columns:
        local_df["Gold_USD"] = pd.to_numeric(source["Gold_USD"], errors="coerce")

    cleaned = local_df.dropna(subset=["Datetime", "Open", "High", "Low", "Close"]).sort_values("Datetime").reset_index(drop=True)
    _cache_set("local_market_data", cleaned, ttl_seconds=600)
    return cleaned.copy()


def _attach_indian_inr_ohlc(
    df_gc: pd.DataFrame,
    df_inr: pd.DataFrame,
    fallback_usd_inr: float,
    parity_factor: float,
) -> pd.DataFrame:
    """Align GC=F USD candles with historical INR=X rates to produce true INR 24K 10g OHLC."""
    work = df_gc.sort_values("Datetime").reset_index(drop=True).copy()
    if df_inr is not None and not df_inr.empty:
        fx = df_inr[["Datetime", "Close"]].rename(columns={"Close": "USD_INR"}).sort_values("Datetime")
        work = pd.merge_asof(work, fx, on="Datetime", direction="nearest")
        work["USD_INR"] = work["USD_INR"].ffill().bfill().fillna(fallback_usd_inr)
    else:
        work["USD_INR"] = fallback_usd_inr

    scale = (work["USD_INR"] / TROY_OUNCE_GRAMS) * 10.0 * parity_factor
    work["Open_USD"] = work["Open"]
    work["High_USD"] = work["High"]
    work["Low_USD"] = work["Low"]
    work["Close_USD"] = work["Close"]

    work["Open_INR"] = work["Open"] * scale
    work["High_INR"] = work["High"] * scale
    work["Low_INR"] = work["Low"] * scale
    work["Close_INR"] = work["Close"] * scale
    return work


def get_daily_dataframe(
    use_cache: bool = True,
    fallback_usd_inr: float = 92.25,
    parity_factor: float = DEFAULT_PARITY_FACTOR,
) -> tuple[pd.DataFrame, bool]:
    """Return daily OHLC DataFrame with both USD COMEX and real Indian INR 24K 10g columns."""
    df_gc = fetch_market_data("GC=F", period="2mo", interval="1d", use_cache=use_cache)
    if df_gc.empty or len(df_gc) < 8:
        df_local = load_local_market_data()
        if df_local.empty:
            return df_local, True
        if "Gold_USD" in df_local.columns and "USD_INR" in df_local.columns:
            tail = df_local.tail(45).reset_index(drop=True).copy()
            tail["Open_INR"] = tail["Open"]
            tail["High_INR"] = tail["High"]
            tail["Low_INR"] = tail["Low"]
            tail["Close_INR"] = tail["Close"]
            ratio_usd = tail["Gold_USD"] / tail["Close"].replace(0, np.nan)
            tail["Open_USD"] = tail["Open"] * ratio_usd
            tail["High_USD"] = tail["High"] * ratio_usd
            tail["Low_USD"] = tail["Low"] * ratio_usd
            tail["Close_USD"] = tail["Gold_USD"]
            return tail, True
        # Legacy USD CSV fallback
        tail = df_local.tail(45).reset_index(drop=True).copy()
        return _attach_indian_inr_ohlc(tail, pd.DataFrame(), fallback_usd_inr, parity_factor), True

    df_inr = fetch_market_data("INR=X", period="2mo", interval="1d", use_cache=use_cache)
    return _attach_indian_inr_ohlc(df_gc, df_inr, fallback_usd_inr, parity_factor), False


def _predict_from_series(model: Any, close_values: np.ndarray) -> tuple[float, float, float, float]:
    """Compute momentum ratios and model prediction from a chronological Close array."""
    d_today = float(close_values[-1])
    d_1 = float(close_values[-2])
    d_2 = float(close_values[-3])
    d_6 = float(close_values[-7])

    r12 = float(d_today / d_1) if d_1 > 0 else 1.0
    r13 = float(d_today / d_2) if d_2 > 0 else 1.0
    r17 = float(d_today / d_6) if d_6 > 0 else 1.0

    features = pd.DataFrame([{"ratio_1_2": r12, "ratio_1_3": r13, "ratio_1_7": r17}])
    predicted_ratio = float(model.predict(features)[0])
    return r12, r13, r17, predicted_ratio


def compute_daily_forecast(
    model: Any,
    df_daily: pd.DataFrame,
    retail_latest_date: str | None = None,
) -> dict[str, Any]:
    """Compute next-day ML multiplier on real Indian INR gold prices (and USD COMEX)."""
    if df_daily.empty or len(df_daily) < 8:
        raise ValueError("Insufficient market data (need at least 8 daily observations).")

    inr_col = "Close_INR" if "Close_INR" in df_daily.columns else "Close"
    usd_col = "Close_USD" if "Close_USD" in df_daily.columns else "Close"

    r12_inr, r13_inr, r17_inr, pred_ratio_inr = _predict_from_series(
        model, df_daily[inr_col].to_numpy(dtype=float)
    )
    r12_usd, r13_usd, r17_usd, pred_ratio_usd = _predict_from_series(
        model, df_daily[usd_col].to_numpy(dtype=float)
    )

    latest_market_date = df_daily["Datetime"].iloc[-1].date()
    next_trading_day = (pd.Timestamp(latest_market_date) + pd.offsets.BDay(1)).date()

    indian_today_date = latest_market_date
    if retail_latest_date:
        try:
            parsed_retail = pd.to_datetime(retail_latest_date).date()
            if parsed_retail > indian_today_date:
                indian_today_date = parsed_retail
        except Exception:
            pass
    indian_next_day = (pd.Timestamp(indian_today_date) + pd.offsets.BDay(1)).date()

    return {
        # Primary Indian INR forecast metrics
        "r12": r12_inr,
        "r13": r13_inr,
        "r17": r17_inr,
        "predicted_ratio": pred_ratio_inr,
        "latest_close_inr": float(df_daily[inr_col].iloc[-1]),
        # Secondary COMEX USD forecast metrics
        "r12_usd": r12_usd,
        "r13_usd": r13_usd,
        "r17_usd": r17_usd,
        "predicted_ratio_usd": pred_ratio_usd,
        "latest_close_usd": float(df_daily[usd_col].iloc[-1]),
        # Dates
        "latest_market_date": latest_market_date.isoformat(),
        "next_trading_day": next_trading_day.isoformat(),
        "today_str": latest_market_date.strftime("%d %b %Y"),
        "next_day_str": next_trading_day.strftime("%d %b %Y"),
        "indian_today_str": indian_today_date.strftime("%d %b %Y"),
        "indian_next_day_str": indian_next_day.strftime("%d %b %Y"),
    }


TIMEFRAME_MAP: dict[str, tuple[str, str, datetime.timedelta]] = {
    "15m": ("1mo", "15m", datetime.timedelta(minutes=15)),
    "1h": ("1mo", "1h", datetime.timedelta(hours=1)),
    "4h": ("1mo", "4h", datetime.timedelta(hours=4)),
    "1d": ("2mo", "1d", datetime.timedelta(days=1)),
}


def _compute_insample_predictions(model: Any, close_series: pd.Series) -> list[float | None]:
    work = pd.DataFrame({"Close": close_series.astype(float)})
    work["p1"] = work["Close"].shift(1)
    work["p2"] = work["Close"].shift(2)
    work["p3"] = work["Close"].shift(3)
    work["p7"] = work["Close"].shift(7)
    work["ratio_1_2"] = work["p1"] / work["p2"]
    work["ratio_1_3"] = work["p1"] / work["p3"]
    work["ratio_1_7"] = work["p1"] / work["p7"]

    features = ["ratio_1_2", "ratio_1_3", "ratio_1_7"]
    work["pred"] = np.nan
    valid_idx = work.dropna(subset=features).index
    if not valid_idx.empty:
        try:
            pred_ratios = model.predict(work.loc[valid_idx, features])
            work.loc[valid_idx, "pred"] = work.loc[valid_idx, "p1"] * pred_ratios
        except Exception:
            pass
    return [None if pd.isna(x) else float(x) for x in work["pred"]]


def build_chart_payload(
    model: Any,
    timeframe: str = "1d",
    use_cache: bool = True,
    live_market: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build dual Indian INR and USD OHLC + ML tracking series for the selected timeframe."""
    tf = timeframe if timeframe in TIMEFRAME_MAP else "1d"
    period, interval, step_delta = TIMEFRAME_MAP[tf]

    market = live_market or fetch_live_market_overview(use_cache=use_cache)
    fallback_usd_inr = float(market.get("usd_inr", 92.25))
    parity_factor = float(market.get("india_parity_factor", DEFAULT_PARITY_FACTOR))

    df_daily, daily_fallback = get_daily_dataframe(
        use_cache=use_cache,
        fallback_usd_inr=fallback_usd_inr,
        parity_factor=parity_factor,
    )
    if df_daily.empty or len(df_daily) < 8:
        raise ValueError("Market data is unavailable. Add a valid CSV file in the data folder.")

    forecast_meta = compute_daily_forecast(
        model,
        df_daily,
        retail_latest_date=market.get("retail_latest_date"),
    )
    fallback_used = daily_fallback

    if tf == "1d":
        work = df_daily.copy()
    else:
        df_gc = fetch_market_data("GC=F", period=period, interval=interval, use_cache=use_cache)
        if df_gc.empty or len(df_gc) < 8:
            work = df_daily.copy()
            fallback_used = True
            tf = "1d"
            step_delta = TIMEFRAME_MAP["1d"][2]
        else:
            df_inr = fetch_market_data("INR=X", period=period, interval=interval, use_cache=use_cache)
            work = _attach_indian_inr_ohlc(df_gc, df_inr, fallback_usd_inr, parity_factor)

    pred_usd = _compute_insample_predictions(model, work["Close_USD"])
    pred_inr = _compute_insample_predictions(model, work["Close_INR"])

    last_dt = work["Datetime"].iloc[-1]
    last_close_usd = float(work["Close_USD"].iloc[-1])
    last_close_inr = float(work["Close_INR"].iloc[-1])

    if tf == "1d":
        future_dt = pd.Timestamp(forecast_meta["next_trading_day"])
        target_label = f"Forecast Target ({forecast_meta['next_day_str']})"
    else:
        future_dt = last_dt + step_delta
        target_label = f"Next Step ({future_dt.strftime('%d %b %H:%M')})"

    future_close_usd = last_close_usd * forecast_meta["predicted_ratio_usd"]
    future_close_inr = last_close_inr * forecast_meta["predicted_ratio"]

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
        "today_str": forecast_meta["today_str"],
        "next_day_str": forecast_meta["next_day_str"],
        "target_label": target_label,
        "future_dt": future_dt_str,
        "timestamps": timestamps,
        # Real Indian INR series (GC=F * historical INR=X * India parity)
        "latest_close_inr": last_close_inr,
        "predicted_ratio_inr": forecast_meta["predicted_ratio"],
        "future_close_inr": float(future_close_inr),
        "open_inr": [float(x) for x in work["Open_INR"]],
        "high_inr": [float(x) for x in work["High_INR"]],
        "low_inr": [float(x) for x in work["Low_INR"]],
        "close_inr": [float(x) for x in work["Close_INR"]],
        "predicted_inr": pred_inr,
        # COMEX USD series
        "latest_close_raw": last_close_usd,
        "predicted_ratio": forecast_meta["predicted_ratio_usd"],
        "future_close_raw": float(future_close_usd),
        "open": [float(x) for x in work["Open_USD"]],
        "high": [float(x) for x in work["High_USD"]],
        "low": [float(x) for x in work["Low_USD"]],
        "close": [float(x) for x in work["Close_USD"]],
        "predicted": pred_usd,
    }
