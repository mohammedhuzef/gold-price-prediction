import yfinance as yf
import requests

print("--- Testing yfinance GC=F ---")
try:
    gc = yf.Ticker("GC=F")
    print("fast_info last_price:", gc.fast_info.last_price, "prev:", gc.fast_info.previous_close)
    df = yf.download("GC=F", period="5d", interval="1d", progress=False)
    print("df shape:", df.shape)
    print(df.tail(2))
except Exception as e:
    print("yfinance error:", e)

print("--- Testing yfinance INR=X ---")
try:
    inr = yf.Ticker("INR=X")
    print("INR=X:", inr.fast_info.last_price)
except Exception as e:
    print("INR error:", e)

print("--- Testing goodreturns.in ---")
try:
    r = requests.get("https://www.goodreturns.in/gold-rates/", headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=10)
    print("goodreturns status:", r.status_code, "len:", len(r.text))
except Exception as e:
    print("goodreturns error:", e)
