from app import fetch_market_data

for tf, (p, i) in [("15m", ("5d", "15m")), ("1h", ("1mo", "1h")), ("4h", ("1mo", "1h")), ("1d", ("2mo", "1d"))]:
    df = fetch_market_data("GC=F", period=p, interval=i)
    print(f"Timeframe {tf} (p={p}, i={i}): rows={len(df)}")
    if not df.empty:
        print(f"  First: {df['Datetime'].iloc[0]}, Last: {df['Datetime'].iloc[-1]}, Close: {df['Close'].iloc[-1]}")
