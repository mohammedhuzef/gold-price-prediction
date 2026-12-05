import yfinance as yf
import pandas as pd
from app import fetch_market_data, fetch_live_market_overview

print("Testing fetch_market_data:")
df = fetch_market_data("GC=F", period="2mo", interval="1d")
print("df shape:", df.shape)
if not df.empty:
    print("df columns:", df.columns.tolist())
    print("Latest row:")
    print(df.iloc[-1])

print("\nTesting fetch_live_market_overview:")
lo = fetch_live_market_overview()
print("lo status:", lo["status"])
print("lo source:", lo["source_label"])
print("lo benchmark_24k_10g:", lo["benchmark_24k_10g"])
print("lo gold_usd:", lo["gold_usd"])
print("lo usd_inr:", lo["usd_inr"])
