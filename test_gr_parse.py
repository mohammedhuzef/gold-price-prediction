import requests, re
from bs4 import BeautifulSoup

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
r = requests.get('https://www.goodreturns.in/gold-rates/', headers=headers, timeout=10)
soup = BeautifulSoup(r.text, 'html.parser')
tables = soup.find_all('table')

benchmark_24k_10g = None
benchmark_22k_10g = None
today_shift = 0.0
today_pct = 0.0
cities = {}

for table in tables:
    rows = table.find_all('tr')
    if not rows:
        continue
    hdr = [c.get_text(strip=True) for c in rows[0].find_all(['td', 'th'])]
    if 'Gram' in hdr and '24K' in hdr and '22K' in hdr:
        for row in rows[1:]:
            cols = [c.get_text(strip=True) for c in row.find_all(['td', 'th'])]
            if cols and cols[0] == '10':
                c24 = cols[1].split('(')[0].replace('₹', '').replace(',', '').strip()
                c22 = cols[2].split('(')[0].replace('₹', '').replace(',', '').strip()
                benchmark_24k_10g = float(c24)
                benchmark_22k_10g = float(c22)
                m = re.search(r'\(([-+]?[\d,.]+)\)', cols[1])
                if m:
                    today_shift = float(m.group(1).replace(',', ''))
                    prev = benchmark_24k_10g - today_shift
                    if prev > 0:
                        today_pct = (today_shift / prev) * 100.0
    elif 'City' in hdr and '24K' in hdr and '22K' in hdr:
        for row in rows[1:]:
            cols = [c.get_text(strip=True) for c in row.find_all(['td', 'th'])]
            if len(cols) >= 3:
                city = cols[0]
                n24 = re.findall(r'[\d.]+', cols[1].split('(')[0].replace(',', ''))
                n22 = re.findall(r'[\d.]+', cols[2].split('(')[0].replace(',', ''))
                if n24 and n22:
                    p24 = float(n24[0]) * 10.0
                    p22 = float(n22[0]) * 10.0
                    cities[city] = {'24k_10g': p24, '22k_10g': p22}

print('Benchmark 24K 10g:', benchmark_24k_10g)
print('Benchmark 22K 10g:', benchmark_22k_10g)
print(f'Today Shift: {today_shift:+,.2f} ({today_pct:+.2f}%)')
print(f'Cities extracted ({len(cities)}):')
for k, v in list(cities.items())[:8]:
    print(f"  {k}: 24K=₹{v['24k_10g']:,.0f}, 22K=₹{v['22k_10g']:,.0f}")
