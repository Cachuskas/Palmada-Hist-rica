#!/usr/bin/env python3
"""
Descarga velas a un CSV compatible con backtest.py y search.py.

  pip install ccxt yfinance pandas
  python fetch_data.py crypto BTC/USDT 730 btc.csv 1h     # 2 años de velas de 1 hora (Binance)
  python fetch_data.py crypto ETH/USDT 730 eth.csv 1h
  python fetch_data.py crypto BTC/USDT 30 btc_m1.csv      # sin ultimo dato = velas de 1 minuto
  python fetch_data.py stock AAPL 700 aapl.csv 1h         # Yahoo: 1h hasta ~2 años, 1m solo 7 dias
  python fetch_data.py stock ^GSPC 9000 sp500.csv 1d      # velas DIARIAS: historia larga (25 años)

Para entradas en H1/H4 basta con velas de 1 hora. Para M5/M15 hacen falta velas de 1 minuto.
Nota: este script no se ha podido probar en el entorno donde se escribio (sin internet).
"""
import sys
import time

import pandas as pd


def crypto(symbol, days, tf="1m", exchange="binance"):
    import ccxt
    ex = getattr(ccxt, exchange)()
    step = int(ex.parse_timeframe(tf) * 1000)
    now = ex.milliseconds()
    since = now - int(days) * 86_400_000
    rows = []
    while since < now:
        batch = ex.fetch_ohlcv(symbol, tf, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + step
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return df.drop_duplicates("timestamp")


def stock(ticker, days, tf="1m"):
    import yfinance as yf
    if tf in ("1d", "1wk"):      # diario: sin limite de historia
        start = (pd.Timestamp.today() - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")
        df = yf.download(ticker, interval=tf, start=start, auto_adjust=False, progress=False)
    else:
        limit = 7 if tf == "1m" else 729
        df = yf.download(ticker, interval=tf, period=f"{min(int(days), limit)}d",
                         auto_adjust=False, progress=False)
    df.columns = [str(c[0] if isinstance(c, tuple) else c).lower() for c in df.columns]
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"datetime": "timestamp", "date": "timestamp"})
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6) or sys.argv[1] not in ("crypto", "stock"):
        sys.exit(__doc__)
    kind, sym, days, out = sys.argv[1:5]
    tf = sys.argv[5] if len(sys.argv) == 6 else "1m"
    data = crypto(sym, days, tf) if kind == "crypto" else stock(sym, days, tf)
    data.to_csv(out, index=False)
    print(f"{len(data):,} velas guardadas en {out}")
