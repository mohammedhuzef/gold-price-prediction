import pandas as pd
import yfinance as yf
import numpy as np

# Load existing csv
csv_path = "data/Gold Price (2013-2023).csv"
df_old = pd.read_csv(csv_path)
df_old["Date"] = pd.to_datetime(df_old["Date"], errors="coerce")
df_old["Price"] = pd.to_numeric(df_old["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
df_old = df_old.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)
last_old_date = df_old["Date"].max()
print(f"Old CSV: {len(df_old)} rows, from {df_old['Date'].min().date()} to {last_old_date.date()}")

# Fetch newer data from yfinance
df_yf = yf.download("GC=F", start=str(last_old_date.date()), progress=False)
if isinstance(df_yf.columns, pd.MultiIndex):
    df_yf = df_yf.xs("GC=F", level=-1, axis=1)

df_new = pd.DataFrame({
    "Date": pd.to_datetime(df_yf.index),
    "Price": df_yf["Close"].astype(float).values,
    "Open": df_yf["Open"].astype(float).values,
    "High": df_yf["High"].astype(float).values,
    "Low": df_yf["Low"].astype(float).values,
    "Vol.": df_yf["Volume"].astype(str).values,
    "Change %": "0.0%"
}).dropna(subset=["Date", "Price"])

# Remove timezone if any
if getattr(df_new["Date"].dt, "tz", None) is not None:
    df_new["Date"] = df_new["Date"].dt.tz_localize(None)

# Combine
combined = pd.concat([df_old[df_old["Date"] < df_new["Date"].min()], df_new], ignore_index=True)
combined = combined.sort_values("Date").reset_index(drop=True)
print(f"Combined: {len(combined)} rows, from {combined['Date'].min().date()} to {combined['Date'].max().date()}")
print(combined.tail(3))
