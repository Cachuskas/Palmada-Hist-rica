"""
Bot SIMULADO del Nasdaq: "impulsos dominantes" en velas de 4 horas -> avisos por Telegram.

Regla (la misma que se probo con 2 anos de datos: 59 operaciones, 44 % de acierto, +0,24 R de media):
  1. Puntos de giro (fractales de 3 velas a cada lado).
  2. Impulso dominante: tramo que rompe el maximo (o minimo) anterior, mide al menos 2 ATR
     y es 1,5 veces mas grande que la correccion anterior.
  3. Solo a favor de la tendencia: precio por encima (compras) o por debajo (ventas) de la EMA 200.
  4. Orden LIMITADA en el retroceso del 61,8 % del impulso. Valida 30 velas (5 dias).
     Se anula si el precio rompe el origen del impulso o se aleja medio impulso sin retroceder.
  5. SL: origen del impulso -/+ 0,1 ATR. TP: 2 veces el riesgo. Cierre forzoso a las 48 velas (8 dias).

Cada pasada recalcula todo con los precios de Yahoo (futuro NQ=F, velas de 1 h agrupadas en 4 h)
y avisa SOLO de lo nuevo desde que se arranco el bot: orden nueva, orden ejecutada, orden anulada
y operacion cerrada. Nunca opera de verdad: las ordenes las pones tu en MT5 si quieres.

Uso:
  python nasdaq_bot.py              # una pasada
  python nasdaq_bot.py --test       # mensaje de prueba a Telegram
  python nasdaq_bot.py --backtest   # muestra el resultado de la regla en todo el historico
"""
import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SYMBOL = "NQ=F"
STATE = "nasdaq_state.json"
TRADES = "nasdaq_trades.csv"
FIB, K, MIN_ATR, DOM, RR, VALID, HOLD = 0.618, 3, 2.0, 1.5, 2.0, 30, 48
RISK_EUR = 10.0          # riesgo por operacion para calcular el tamano (1 % de 1000)
COST = 0.00008           # coste por lado (spread + comision aprox. de un CFD)
UA = "Mozilla/5.0 (compatible; nasdaq-bot/1.0)"


# ------------------------------------------------------------------ datos
def fetch(csv=None):
    if csv:   # solo para pruebas: velas de 1 h guardadas (timestamp en ms, open, high, low, close)
        d = pd.read_csv(csv)
        d.index = pd.to_datetime(d.pop("timestamp"), unit="ms", utc=True)
        return _h4(d[["open", "high", "low", "close"]])
    last = None
    for host in ("query2", "query1"):
        try:
            url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=730d&interval=1h" % (
                host, urllib.parse.quote(SYMBOL))
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            d = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"]},
                             index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
            break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise last
    return _h4(d)


def _h4(d):
    d = d[~d.index.duplicated()].sort_index()
    h4 = d.resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = pd.Timestamp.now(tz="UTC")
    h4 = h4[h4.index + pd.Timedelta(hours=4) <= now]      # solo velas cerradas
    return h4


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
                 entry=entry, stop=stop, tp=tp, risk=risk, until=idx[conf] + pd.Timedelta(hours=4 * VALID),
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
            s.update(R=((c[x] - entry) if up else (entry - c[x])) / risk, exit=idx[x], why="tiempo máximo (48 velas)")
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


def madrid(ts):
    return ts.tz_convert("Europe/Madrid").strftime("%d/%m %H:%M")


def p(x):
    return "{:,.1f}".format(x).replace(",", "X").replace(".", ",").replace("X", ".")


def msg_order(s):
    lado = "🟢 COMPRA (orden limitada)" if s["up"] else "🔴 VENTA (orden limitada)"
    pts = s["risk"]
    return "\n".join([
        "📊 NASDAQ · Impulso dominante (simulado)",
        "",
        "Nueva orden: %s" % lado,
        "Entrada %s · SL %s · TP %s (2:1)" % (p(s["entry"]), p(s["stop"]), p(s["tp"])),
        "Riesgo %s puntos → para arriesgar %.0f € usa %s € por punto" % (p(pts), RISK_EUR, ("%.2f" % (RISK_EUR / pts)).replace(".", ",")),
        "Válida hasta %s (Madrid) si no se ejecuta antes." % madrid(s["until"]),
        "",
        "Estrategia en prueba: 59 operaciones en 2 años, 44 % de acierto. Solo en demo.",
    ])


def msg_fill(s):
    return "📊 NASDAQ · ✅ Orden ejecutada a %s (%s). SL %s · TP %s." % (
        p(s["entry"]), madrid(s["fill"]), p(s["stop"]), p(s["tp"]))


def msg_cancel(s):
    return "📊 NASDAQ · ⛔ Orden anulada (%s): %s. Si la tenías puesta en MT5, quítala." % (
        "compra" if s["up"] else "venta", s["why"])


def msg_close(s):
    icon = "🎯" if s["R"] > 0 else "🛑"
    return "📊 NASDAQ · %s Operación cerrada por %s: %s R (%s)." % (
        icon, s["why"], ("%+.2f" % s["R"]).replace(".", ","), madrid(s["exit"]))


def backtest(d):
    ss = [s for s in setups(d) if s["status"] == "cerrada"]
    start = d.index[0] + pd.Timedelta(days=60)
    ss = [s for s in ss if s["fill"] >= start]
    r = np.array([s["R"] for s in ss])
    weeks = (d.index[-1] - start).days / 7
    print("%d operaciones (%.1f/semana), acierto %.0f %%, media %+.2f R, total %+.1f R" % (
        len(r), len(r) / weeks, (r > 0).mean() * 100, r.mean(), r.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", help="solo para pruebas: usar un archivo de velas de 1 h en vez de Yahoo")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📊 Prueba: el bot del Nasdaq (impulsos dominantes, simulado) funciona.") else 1)
    d = fetch(a.csv)
    if a.backtest:
        backtest(d)
        return
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start = pd.Timestamp(st["start"])
    sent = set(st["sent"])
    ss = setups(d)
    new = []
    for s in ss:
        if s["placed"] < start:
            continue
        k = s["key"]
        new.append(("o|" + k, s, msg_order))
        if s["fill"] is not None:
            new.append(("f|" + k, s, msg_fill))
        if s["status"] == "anulada":
            new.append(("x|" + k, s, msg_cancel))
        if s["status"] == "cerrada":
            new.append(("c|" + k, s, msg_close))
    if first:
        send("📊 Bot del Nasdaq en marcha (simulado). Te avisaré de cada orden nueva, ejecución, anulación y cierre.")
    for key, s, fn in new:
        if key in sent:
            continue
        if send(fn(s)):
            sent.add(key)
    # registro de operaciones cerradas
    rows = [s for s in ss if s["status"] == "cerrada" and s["placed"] >= start]
    if rows:
        pd.DataFrame([{"orden": s["placed"], "lado": "compra" if s["up"] else "venta", "entrada": round(s["entry"], 2),
                       "sl": round(s["stop"], 2), "tp": round(s["tp"], 2), "ejecutada": s["fill"],
                       "cierre": s["exit"], "motivo": s["why"], "R": round(s["R"], 3)} for s in rows]).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-2000:], "start": st["start"]}, open(STATE, "w"))
    last = d.index[-1]
    print("Pasada completada: ultima vela %s, %d ordenes desde el arranque, %d avisos." % (
        last, len([s for s in ss if s["placed"] >= start]), len([k for k, _, _ in new if k in sent])))


if __name__ == "__main__":
    main()
