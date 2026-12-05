import requests
from bs4 import BeautifulSoup
import re

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
try:
    r = requests.get("https://www.goodreturns.in/gold-rates/", headers=headers, timeout=10)
    print("status:", r.status_code)
    soup = BeautifulSoup(r.text, "html.parser")
    tables = soup.find_all("table")
    print("Found tables count:", len(tables))
    for i, t in enumerate(tables[:10]):
        rows = t.find_all("tr")
        if rows:
            hdr = [c.get_text(strip=True) for c in rows[0].find_all(["td", "th"])]
            print(f"Table {i} header:", hdr)
            if len(rows) > 1:
                sample = [c.get_text(strip=True) for c in rows[1].find_all(["td", "th"])]
                print(f"Table {i} row 1:", sample)
except Exception as e:
    print("error:", e)
