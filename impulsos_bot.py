"""
Bot SIMULADO de "impulsos dominantes" en velas DIARIAS: Nasdaq 100, S&P 500, Dow Jones y Russell 2000 -> Telegram.

Es la estrategia de Kevin Furest en la version codificada que mejor resultado dio en las pruebas:
  1. Puntos de giro (fractales de 3 velas a cada lado).
  2. Impulso dominante: tramo que rompe el maximo (o minimo) anterior, mide al menos 2 ATR
     y es 1,5 veces mas grande que la correccion anterior.
  3. Solo a favor de la tendencia: precio por encima (compras) o por debajo (ventas) de la EMA 200.
  4. Orden LIMITADA en el retroceso del 61,8 % del impulso. Valida 30 dias de mercado.
     Se anula si el precio rompe el origen del impulso o se aleja medio impulso sin retroceder.
  5. SL: origen del impulso -/+ 0,1 ATR. TP: 2 veces el riesgo. Cierre forzoso a los 48 dias de mercado.

Resultados historicos (indices de contado, decadas de datos, costes incluidos):
  Nasdaq 100: 150 operaciones, +0,24 R de media · S&P 500: 208, +0,27 R
  Dow Jones: 149, +0,20 R · Russell 2000: 156, +0,17 R · positiva en las dos mitades del historico en los 4.
  En cripto, oro, EUR/USD y DAX no funciona; en velas de 4 horas solo en el Nasdaq.

Usa los indices de CONTADO de Yahoo (sesion de 9:30 a 16:00 de Nueva York), como en las pruebas. Como el CFD
de tu broker puede diferir unos puntos, el aviso da tambien las DISTANCIAS del SL y del TP respecto a la entrada.
Nunca opera de verdad.

Uso:
  python impulsos_bot.py              # una pasada
  python impulsos_bot.py --test       # mensaje de prueba a Telegram
  python impulsos_bot.py --backtest   # resultado de la regla con los datos descargados
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MARKETS = {"NASDAQ 100": "^NDX", "S&P 500": "^GSPC", "DOW JONES": "^DJI", "RUSSELL 2000": "^RUT"}
STATE = "impulsos_state.json"
TRADES = "impulsos_trades.csv"
FIB, K, MIN_ATR, DOM, RR, VALID, HOLD = 0.618, 3, 2.0, 1.5, 2.0, 30, 48
RISK_EUR = 10.0          # riesgo por operacion para calcular el tamano (1 % de 1000)
COST = 0.00008           # coste por lado (spread + comision aprox. de un CFD)
UA = "Mozilla/5.0"
CLOSE_AFTER = pd.Timedelta(hours=6, minutes=35)   # la vela diaria (marcada a las 9:30 NY) cierra a las 16:00 NY


# ------------------------------------------------------------------ datos
def fetch(symbol):
    last = None
    for host in ("query2", "query1"):
        try:
            url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=5y&interval=1d" % (
                host, urllib.parse.quote(symbol))
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                                  timeout=60).read())["chart"]["result"][0]
            break
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3)
    else:
        raise last
    q = r["indicators"]["quote"][0]
    d = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                     index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
    d = d[~d.index.duplicated()].sort_index()
    return d[d.index + CLOSE_AFTER <= pd.Timestamp.now(tz="UTC")]     # solo velas cerradas


def from_csv(path):
    d = pd.read_csv(path)
    d.index = pd.to_datetime(d.pop("timestamp"), unit="ms", utc=True)
    return d[~d.index.duplicated()].sort_index()[["open", "high", "low", "close"]]


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# ------------------------------------------------------------------ estrategia
def setups(d):
    """Devuelve la lista de ordenes con su desenlace: ejecutada/anulada/pendiente y, si se ejecuto, el cierre."""
    o, h, l, c = [d[x].values for x in ("open", "high", "low", "close")]
    idx, n = d.index, len(d)
    a_ = atr(d).values
    ema = d.close.ewm(span=200, adjust=False).mean().values
    piv = []
    for i in range(K, n - K):
        if h[i] == h[i - K:i + K + 1].max():
            piv.append((i, "H", h[i]))
        if l[i] == l[i - K:i + K + 1].min():
            piv.append((i, "L", l[i]))
    piv.sort()
    alt = []
    for p in piv:
        if alt and alt[-1][1] == p[1]:
            if (p[1] == "H" and p[2] > alt[-1][2]) or (p[1] == "L" and p[2] < alt[-1][2]):
                alt[-1] = p
        else:
            alt.append(p)
    out, busy = [], -1
    for j in range(3, len(alt)):
        a, b = alt[j - 1], alt[j]
        corr = abs(alt[j - 2][2] - alt[j - 1][2])
        leg, i = abs(b[2] - a[2]), b[0]
        conf = i + K
        if conf >= n or np.isnan(a_[i]):
            continue
        up = b[1] == "H"
        bos = b[2] > alt[j - 2][2] if up else b[2] < alt[j - 2][2]
        if not bos or leg < MIN_ATR * a_[i] or leg < DOM * corr:
            continue
        if (up and c[conf] < ema[conf]) or ((not up) and c[conf] > ema[conf]):
            continue
        if conf <= busy:
            continue
        entry = b[2] - FIB * leg if up else b[2] + FIB * leg
        stop = a[2] - 0.1 * a_[i] if up else a[2] + 0.1 * a_[i]
        risk = abs(entry - stop)
        tp = entry + RR * risk if up else entry - RR * risk
        s = dict(key="%s|%s" % (idx[conf].isoformat(), "L" if up else "S"), placed=idx[conf], up=up,
                 entry=entry, stop=stop, tp=tp, risk=risk, until=idx[conf] + pd.offsets.BDay(VALID),
                 status="pendiente", fill=None, exit=None, R=None, why=None)
        e = None
        for t in range(conf + 1, min(conf + 1 + VALID, n)):
            if t <= busy:
                break
            if (up and l[t] <= stop) or ((not up) and h[t] >= stop):
                s.update(status="anulada", why="el precio rompió el origen del impulso", exit=idx[t])
                break
            if (up and h[t] >= b[2] + 0.5 * leg) or ((not up) and l[t] <= b[2] - 0.5 * leg):
                s.update(status="anulada", why="el precio siguió sin retroceder", exit=idx[t])
                break
            if (up and l[t] <= entry) or ((not up) and h[t] >= entry):
                e = t
                break
        else:
            if conf + VALID < n:
                s.update(status="anulada", why="caducó sin ejecutarse", exit=idx[conf + VALID])
        if e is None:
            out.append(s)
            continue
        s.update(status="abierta", fill=idx[e])
        x = None
        for t in range(e, min(e + HOLD, n)):
            if (l[t] <= stop) if up else (h[t] >= stop):
                s.update(R=-1.0, exit=idx[t], why="SL")
                x = t
                break
            if t > e and ((h[t] >= tp) if up else (l[t] <= tp)):
                s.update(R=RR, exit=idx[t], why="TP")
                x = t
                break
        if x is None and e + HOLD <= n:
            x = e + HOLD - 1
            s.update(R=((c[x] - entry) if up else (entry - c[x])) / risk, exit=idx[x], why="tiempo máximo (48 días de mercado)")
        if s["R"] is not None:
            s["R"] -= 2 * COST * entry / risk
            s["status"] = "cerrada"
            busy = x
        else:
            busy = n          # sigue abierta: no se buscan mas ordenes hasta que cierre
        out.append(s)
    return out


# ------------------------------------------------------------------ avisos
def send(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print(text + "\n")
    if not token or not chat:
        print("  (faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID: no se envia)")
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(
                "https://api.telegram.org/bot%s/sendMessage" % token, data=data), timeout=30) as r:
            return r.status == 200
    except Exception as ex:  # noqa: BLE001
        print("  (no pude enviar a Telegram: %s)" % str(ex)[:100])
        return False


def num(x, dec=1):
    return ("{:,.%df}" % dec).format(x).replace(",", "X").replace(".", ",").replace("X", ".")


def day(ts):
    return ts.strftime("%d/%m")


def msg_order(name, s):
    lado = "🟢 COMPRA (orden limitada)" if s["up"] else "🔴 VENTA (orden limitada)"
    return "\n".join([
        "📈 Impulso dominante diario · %s (simulado)" % name,
        "",
        "Nueva orden: %s" % lado,
        "Entrada %s · SL %s · TP %s (2:1) en el índice" % (num(s["entry"]), num(s["stop"]), num(s["tp"])),
        "En tu CFD: SL a %s puntos y TP a %s puntos de la entrada" % (num(s["risk"]), num(RR * s["risk"])),
        "Para arriesgar %.0f € usa %s € por punto" % (RISK_EUR, num(RISK_EUR / s["risk"], 2)),
        "Válida hasta el %s si no se ejecuta antes." % day(s["until"]),
        "",
        "Por qué: impulso que rompió la estructura a favor de la tendencia; se entra en su retroceso del 61,8 %.",
        "Histórico en índices de EE. UU.: +0,17 a +0,27 R por operación. Solo en demo.",
    ])


def msg_fill(name, s):
    return "📈 %s · ✅ Orden ejecutada a %s (%s). SL %s · TP %s." % (
        name, num(s["entry"]), day(s["fill"]), num(s["stop"]), num(s["tp"]))


def msg_cancel(name, s):
    return "📈 %s · ⛔ Orden anulada (%s): %s. Si la tenías puesta en MT5, quítala." % (
        name, "compra" if s["up"] else "venta", s["why"])


def msg_close(name, s):
    icon = "🎯" if s["R"] > 0 else "🛑"
    return "📈 %s · %s Operación cerrada por %s: %s R (%s)." % (
        name, icon, s["why"], ("%+.2f" % s["R"]).replace(".", ","), day(s["exit"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs=4, metavar=("NASDAQ", "SP500", "DOW", "RUSSELL"),
                    help="solo para pruebas: archivos de velas diarias en vez de Yahoo")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📈 Prueba: el bot de impulsos dominantes diario (Nasdaq, S&P 500, Dow y Russell) funciona.") else 1)
    data = {}
    for k, (name, sym) in enumerate(MARKETS.items()):
        try:
            data[name] = from_csv(a.csv[k]) if a.csv else fetch(sym)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (name, str(e)[:80]))
    if a.backtest:
        for name, d in data.items():
            r = np.array([s["R"] for s in setups(d) if s["status"] == "cerrada" and s["fill"] >= d.index[min(201, len(d) - 1)]])
            print("%-13s %d operaciones, acierto %.0f %%, media %+.2f R, total %+.1f R" % (
                name, len(r), (r > 0).mean() * 100, r.mean(), r.sum()))
        return
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first:
        send("📈 Bot de impulsos dominantes diario en marcha (simulado): Nasdaq 100, S&P 500, Dow Jones y Russell 2000. "
             "Te avisaré de cada orden nueva, ejecución, anulación y cierre, después del cierre de la bolsa "
             "(sobre las 22:00-23:00 de Madrid).")
    rows = []
    for name, d in data.items():
        for s in setups(d):
            if s["placed"] + CLOSE_AFTER < start:
                continue
            k = name + "|" + s["key"]
            events = [("o|" + k, msg_order)]
            if s["fill"] is not None:
                events.append(("f|" + k, msg_fill))
            if s["status"] == "anulada":
                events.append(("x|" + k, msg_cancel))
            if s["status"] == "cerrada":
                events.append(("c|" + k, msg_close))
                rows.append({"indice": name, "orden": s["placed"].date(), "lado": "compra" if s["up"] else "venta",
                             "entrada": round(s["entry"], 2), "sl": round(s["stop"], 2), "tp": round(s["tp"], 2),
                             "ejecutada": s["fill"].date(), "cierre": s["exit"].date(), "motivo": s["why"],
                             "R": round(s["R"], 3)})
            for key, fn in events:
                if key not in sent and send(fn(name, s)):
                    sent.add(key)
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada: %s" % ", ".join("%s hasta %s" % (n, d.index[-1].date()) for n, d in data.items()))


if __name__ == "__main__":
    main()
