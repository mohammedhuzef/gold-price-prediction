import requests
import re
from bs4 import BeautifulSoup
import yfinance as yf
import pandas as pd

TROY_OUNCE_GRAMS = 31.1034768

DEFAULT_CITY_RATES = {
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

def fetch_live_market_overview() -> dict:
    live_data = {
        "city_rates": DEFAULT_CITY_RATES.copy(),
        "benchmark_24k_10g": 127800.0,
        "benchmark_22k_10g": 117150.0,
        "today_pct_change": 0.0,
        "gold_usd": 3628.00,
        "gold_usd_pct_change": 0.0,
        "usd_inr": 92.90,
        "status": "Online (Live Feeds Active)",
        "source_label": "GoodReturns & COMEX Feeds"
    }

    # 1. COMEX and USD/INR
    try:
        gc = yf.Ticker("GC=F")
        p = gc.fast_info.last_price
        prev = gc.fast_info.previous_close
        if not p:
            h = gc.history(period="5d")
            if not h.empty:
                p = float(h["Close"].iloc[-1])
                prev = float(h["Close"].iloc[-2]) if len(h) > 1 else p
        if p:
            live_data["gold_usd"] = float(p)
        if p and prev:
            live_data["gold_usd_pct_change"] = float(((p - prev) / prev) * 100.0)
    except Exception as e:
        print("GC=F error:", e)

    try:
        inr_t = yf.Ticker("INR=X")
        p_inr = inr_t.fast_info.last_price
        if not p_inr:
            h = inr_t.history(period="5d")
            if not h.empty:
                p_inr = float(h["Close"].iloc[-1])
        if p_inr:
            live_data["usd_inr"] = float(p_inr)
    except Exception as e:
        print("INR=X error:", e)

    # 2. GoodReturns Indian City Rates
    scraped_success = False
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        r = requests.get("https://www.goodreturns.in/gold-rates/", headers=headers, timeout=8)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            tables = soup.find_all("table")
            found_cities = {}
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
                                found_cities["All India Benchmark (Live)"] = {"24k_10g": r24, "22k_10g": r22}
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
                                    "22k_10g": float(p22_raw[0]) * 10.0
                                }

            if found_cities:
                live_data["city_rates"] = found_cities
                live_data["source_label"] = "GoodReturns Live Bullion Feeds"
                live_data["status"] = "Online (Live Feeds Active)"
                scraped_success = True
    except Exception as e:
        print("Goodreturns error:", e)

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

    return live_data

res = fetch_live_market_overview()
print("Result Status:", res["status"])
print("Result Source:", res["source_label"])
print(f"Benchmark 24K: ₹{res['benchmark_24k_10g']:,.2f}")
print(f"Benchmark 22K: ₹{res['benchmark_22k_10g']:,.2f}")
print(f"COMEX USD: ${res['gold_usd']:,.2f} ({res['gold_usd_pct_change']:+.2f}%)")
print(f"USD/INR: ₹{res['usd_inr']:.2f}")
print(f"Shift: {res['today_pct_change']:+.2f}%")
print(f"Cities count: {len(res['city_rates'])}")
