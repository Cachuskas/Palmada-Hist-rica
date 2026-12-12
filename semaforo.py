"""
SEMAFORO (0-4) para las alertas: cuantas de 4 condiciones de mercado van a favor de la operacion.
Solo informativo: NO cambia tamanos ni entradas.

  1. Amplitud: % de 14 mercados sobre su EMA 200 > 60 % (largos) o < 40 % (cortos)
  2. Temporada: la entrada cae entre noviembre y abril
  3. BTC: cierre sobre su EMA 50 (largos) o bajo ella (cortos)
  4. VIX < 15

Historico (~15.000 operaciones de tus bots, 1995-hoy, R por operacion):
  0 puntos +0,04 a +0,24 R · 3 puntos +0,4 a +1,0 R · 4 puntos +1,0 a +1,2 R (en las tres epocas).
En la cartera la mejora es pequena y no esta confirmada: por eso solo se muestra.

TERMOMETRO de volatilidad del propio mercado: ATR 14 / precio frente a su ultimo ano (percentil).
  Historico (8 bots, 3 epocas): 20 % mas tranquilo del ano +0,62 R/op · normal +0,4 · 20 % mas alterado +0,15.
  Tambien solo informativo.
"""
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

UA = "Mozilla/5.0"
BREADTH = ["^NDX", "^GSPC", "^RUT", "^DJI", "GC=F", "SI=F", "HG=F", "AAPL", "AMZN", "NVDA",
           "^N225", "^IBEX", "^GDAXI", "BTC-USD"]
_CACHE = {}
SYMBOLS = {"NASDAQ 100": "^NDX", "S&P 500": "^GSPC", "RUSSELL 2000": "^RUT", "DOW JONES": "^DJI", "ORO": "GC=F",
           "PLATA": "SI=F", "COBRE": "HG=F", "APPLE": "AAPL", "AMAZON": "AMZN", "NVIDIA": "NVDA",
           "NIKKEI 225": "^N225", "IBEX 35": "^IBEX", "DAX": "^GDAXI", "BTC": "BTC-USD", "SOL": "SOL-USD",
           "XRP": "XRP-USD", "BNB": "BNB-USD", "ETH": "ETH-USD", "MICROSOFT": "MSFT", "TESLA": "TSLA"}


def _close(sym):
    return _ohlc(sym)["close"] if not isinstance(_CACHE.get(sym), pd.Series) else _CACHE[sym]


def _ohlc(sym):
    if ("ohlc", sym) in _CACHE:
        return _CACHE[("ohlc", sym)]
    last = None
    for host in ("query2", "query1"):
        try:
            url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=5y&interval=1d" % (
                host, urllib.parse.quote(sym))
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                                  timeout=60).read())["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            d = pd.DataFrame({k: q[k] for k in ("high", "low", "close")}, dtype=float,
                             index=pd.to_datetime(r["timestamp"], unit="s", utc=True).normalize()).dropna()
            d = d[~d.index.duplicated(keep="last")].sort_index()
            _CACHE[("ohlc", sym)] = d
            return d
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2)
    raise last


def _parts():
    if "_parts" in _CACHE:
        return _CACHE["_parts"]
    above = {}
    for s in BREADTH:
        try:
            c = _close(s)
            above[s] = (c > c.ewm(span=200, adjust=False).mean()).where(c.notna())
        except Exception:  # noqa: BLE001
            pass
    br = pd.concat(above, axis=1, sort=True).ffill().mean(axis=1)
    btc = _close("BTC-USD")
    btc_up = btc > btc.ewm(span=50, adjust=False).mean()
    vix = _close("^VIX")
    _CACHE["_parts"] = (br, btc_up, vix)
    return _CACHE["_parts"]


def _asof(s, when):
    s = s[s.index < when]            # solo cierres anteriores al dia de entrada
    return s.iloc[-1] if len(s) else np.nan


def score(dirn, when=None):
    """Puntos (0-4) y detalle para una operacion en direccion dirn (1/-1) que entra el dia 'when'."""
    when = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=12) if when is None else pd.Timestamp(when)
    if when.tzinfo is None:
        when = when.tz_localize("UTC")
    day = when.normalize()
    br, btc_up, vix = _parts()
    b, u, v = _asof(br, day), _asof(btc_up, day), _asof(vix, day)
    det = {
        "amplitud": bool(b > 0.6) if dirn == 1 else bool(b < 0.4),
        "temporada": day.month in (11, 12, 1, 2, 3, 4),
        "BTC": bool(u) if dirn == 1 else (not bool(u)),
        "VIX bajo": bool(v < 15),
    }
    return sum(det.values()), det, b, v


def line(dirn, when=None):
    """Linea para la alerta. Si falla algo devuelve '' y la alerta sale igual."""
    try:
        pts, det, b, v = score(dirn, when)
    except Exception:  # noqa: BLE001
        return ""
    luz = "🟢" if pts >= 3 else ("🟡" if pts >= 1 else "🔴")
    txt = " · ".join("%s %s" % (k, "✅" if ok else "❌") for k, ok in det.items())
    hist = {0: "≈ +0,1 R", 1: "≈ +0,2-0,4 R", 2: "≈ +0,1-0,5 R", 3: "≈ +0,4-1,0 R", 4: "≈ +1,0-1,2 R"}[pts]
    return "🚦 Semáforo %d/4 %s (%s) · histórico con %d puntos: %s por operación. Solo informativo." % (
        pts, luz, txt, pts, hist)


def _symbol(mkt):
    m = str(mkt).upper().split("/")[0].replace(" (KEVIN)", "").strip()
    return SYMBOLS.get(m) or {"NASDAQ": "^NDX", "SP500": "^GSPC", "MSFT": "MSFT", "TSLA": "TSLA"}.get(m)


def vol_pct(mkt, when=None):
    """Percentil (0-1) de la volatilidad ATR14/precio del mercado frente a su ultimo ano, al cierre previo a 'when'."""
    when = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=12) if when is None else pd.Timestamp(when)
    if when.tzinfo is None:
        when = when.tz_localize("UTC")
    sym = _symbol(mkt)
    if sym is None:
        return np.nan
    key = ("volpct", sym)
    if key not in _CACHE:
        d = _ohlc(sym)
        c = d.close
        tr = pd.concat([d.high - d.low, (d.high - c.shift()).abs(), (d.low - c.shift()).abs()], axis=1).max(axis=1)
        _CACHE[key] = ((tr.rolling(14).mean() / c).rolling(250).rank(pct=True)).dropna()
    return _asof(_CACHE[key], when.normalize())


def vol_line(mkt, when=None):
    try:
        p = vol_pct(mkt, when)
    except Exception:  # noqa: BLE001
        return ""
    if p != p:
        return ""
    if p < 0.2:
        t = "🧊 baja (de las más tranquilas del año) · históricamente las mejores (≈ +0,6 R/op.)"
    elif p > 0.8:
        t = "🔥 alta (de las más alteradas del año) · históricamente las peores (≈ +0,15 R/op.)"
    else:
        t = "normal (≈ +0,4 R/op.)"
    return "🌡️ Volatilidad de %s: %s · percentil %d del año. Solo informativo." % (mkt, t, round(100 * p))


def vol_icon(mkt, when=None):
    try:
        p = vol_pct(mkt, when)
    except Exception:  # noqa: BLE001
        return ""
    return "🧊" if p < 0.2 else ("🔥" if p > 0.8 else "")


def with_line(text, dirn, when=None, mkt=None):
    """Mete el semaforo (y el termometro si se da el mercado) debajo del titulo de la alerta."""
    ln = "\n".join(x for x in (line(dirn, when), vol_line(mkt, when) if mkt else "") if x)
    if not ln:
        return text
    head, sep, rest = text.partition("\n")
    return head + "\n" + ln + (sep + rest if sep else "")


if __name__ == "__main__":
    print(line(1))
    print(line(-1))
