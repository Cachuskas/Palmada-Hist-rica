"""
Bot SIMULADO del METODO DE KEVIN FUREST en velas DIARIAS: oro, BTC, ETH y SOL -> Telegram.
(Los indices de EE. UU. con impulsos 61,8 % estan desactivados: ver MARKETS.)
Incluye ademas el ORO con el metodo completo de Kevin Furest (RSI 21 + cajita del 50 %, TP 3:1): ver gold_setups().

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
import semaforo as sm  # semáforo 0-4 (solo informativo)


def _escala():
    """Capital real (cuenta.json); los avisos multiplican el riesgo por capital/1000."""
    try:   # dic. 2026: también crece o baja con el saldo de la cuenta (cuenta.py)
        import cuenta
        return cuenta.escala()
    except Exception:  # noqa: BLE001
        try:
            return max(float(json.load(open("cuenta.json"))["capital"]) / 1000.0, 0.01)
        except Exception:  # noqa: BLE001
            return 1.0


ESCALA = _escala()
import pandas as pd

# Indices desactivados (dic. 2026): desde 2020 apenas aportaban (+15 €/ano con 10 € por operacion).
# Para volver a activarlos, descomenta la linea de abajo.
MARKETS = {}
# MARKETS = {"NASDAQ 100": "^NDX", "S&P 500": "^GSPC", "DOW JONES": "^DJI", "RUSSELL 2000": "^RUT"}
STATE = "impulsos_state.json"
TRADES = "impulsos_trades.csv"
FIB, K, MIN_ATR, DOM, RR, VALID, HOLD = 0.618, 3, 2.0, 1.5, 2.0, 30, 48
RISK_EUR = 10.0          # riesgo por operacion para calcular el tamano (1 % de 1000)
COST = 0.00008           # coste por lado (spread + comision aprox. de un CFD)
UA = "Mozilla/5.0"
CLOSE_AFTER = pd.Timedelta(hours=6, minutes=35)   # la vela diaria (marcada a las 9:30 NY) cierra a las 16:00 NY


# ------------------------------------------------------------------ datos
def _fetch_raw(symbol):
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
    return d[~d.index.duplicated()].sort_index()


def fetch(symbol):
    d = _fetch_raw(symbol)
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


# ------------------------------------------------------------------ METODO DE KEVIN FUREST (RSI 21 + cajita del 50 %)
# Probado en velas diarias, sin mirar datos futuros (el RSI que decide es el del cierre anterior):
#   ORO (GC=F, desde 2000), TP 3:1: 70 operaciones, 43 % de acierto, +0,33 R (mitades +0,14 / +0,52)
#   BTC (desde 2014), TP 5:1: 38 operaciones, +0,78 R (mitades +1,36 / +0,20)
#   ETH (desde 2017), TP 5:1: 29 operaciones, +0,56 R (mitades +0,42 / +0,70)
#   SOL (desde 2020), TP 5:1: 20 operaciones, +0,38 R (mitades +0,23 / +0,54)
# En velas de 4 horas no funciona en cripto.
KEVIN = [
    {"name": "ORO", "symbol": "GC=F", "icon": "🥇", "rr": 3.0, "cost": 0.00008,
     "close_after": pd.Timedelta(hours=17), "hist": "+0,33 R por operación desde 2000", "unit": "punto (dólar)"},
    {"name": "BTC", "symbol": "BTC-USD", "icon": "🟠", "rr": 5.0, "cost": 0.0011,
     "close_after": pd.Timedelta(hours=24), "hist": "+0,78 R por operación desde 2014", "unit": "dólar de precio"},
    {"name": "ETH", "symbol": "ETH-USD", "icon": "🔷", "rr": 5.0, "cost": 0.0011,
     "close_after": pd.Timedelta(hours=24), "hist": "+0,56 R por operación desde 2017", "unit": "dólar de precio"},
    {"name": "SOL", "symbol": "SOL-USD", "icon": "🟣", "rr": 5.0, "cost": 0.0011,
     "close_after": pd.Timedelta(hours=24), "hist": "+0,38 R por operación desde 2020", "unit": "dólar de precio"},
]
GOLD = KEVIN[0]
KV_FIB, KV_VALID, KV_HOLD = 0.5, 30, 60


def rsi(close, n=21):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).values


def _pivots_alt(d):
    h, l, n = d.high.values, d.low.values, len(d)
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
    return alt


def _alt_events(d):
    """Zigzag CAUSAL: recorre los giros en el orden en que se confirman (K velas despues) y devuelve cada estado
    nuevo del ultimo tramo como (alt_hasta_ese_momento[-4:], indice_de_anulacion). Si mas tarde se confirma un giro
    mas extremo del mismo tipo, el tramo cambia: la orden del tramo viejo se anula ese dia (en vivo no se sabe antes)."""
    h, l, n = d.high.values, d.low.values, len(d)
    piv = []
    for i in range(K, n - K):
        if h[i] == h[i - K:i + K + 1].max():
            piv.append((i, "H", h[i]))
        if l[i] == l[i - K:i + K + 1].min():
            piv.append((i, "L", l[i]))
    piv.sort()
    alt, ev = [], []
    for p in piv:
        if alt and alt[-1][1] == p[1]:
            if not ((p[1] == "H" and p[2] > alt[-1][2]) or (p[1] == "L" and p[2] < alt[-1][2])):
                continue
            if ev and ev[-1][0][-1] == alt[-1]:
                ev[-1][1] = p[0] + K          # el tramo anterior deja de valer al confirmarse este giro
            alt[-1] = p
        else:
            alt.append(p)
        if len(alt) >= 4:
            ev.append([list(alt[-4:]), None])
    return ev


def kevin_setups(d, g=GOLD):
    """Cada setup lleva sus eventos diarios: activa/desactiva (segun el RSI del cierre anterior), ejecucion,
    anulacion y cierre. 'ok_for' = el RSI del cierre del dia t-1 permite tener la orden puesta el dia t."""
    h, l, c = d.high.values, d.low.values, d.close.values
    a_, r = atr(d).values, rsi(d.close)
    idx, n = d.index, len(d)
    out, busy = [], 0
    for al, cancel in _alt_events(d):
        o_, b = al[-2], al[-1]
        corr, leg, i = abs(al[-3][2] - al[-2][2]), abs(b[2] - o_[2]), b[0]
        bos_ref = al[-3][2]
        conf = i + K
        if conf >= n or conf < 201 or conf <= busy or np.isnan(a_[i]):
            continue
        up = b[1] == "H"
        bos = b[2] > bos_ref if up else b[2] < bos_ref
        if not bos or leg < MIN_ATR * a_[i] or leg < DOM * corr:
            continue
        if np.isnan(r[conf - 1]) or (up and r[conf - 1] < 50) or ((not up) and r[conf - 1] > 50):
            continue
        sg = 1 if up else -1
        entry, stop = b[2] - sg * KV_FIB * leg, o_[2] - sg * 0.1 * a_[i]

        def ok_for(t):
            rp = r[t - 1]
            win = r[max(0, t - 4):t]
            return bool(45 <= rp <= 55 or (up and rp > 45 and win.min() <= 55) or ((not up) and rp < 55 and win.max() >= 45))
        s = dict(key=idx[conf].strftime("%Y-%m-%d") + ("L" if up else "S"), placed=idx[conf], up=up, entry=entry,
                 stop=stop, risk=abs(entry - stop), tp=entry + sg * g["rr"] * abs(entry - stop), events=[],
                 status="pendiente", fill=None, exit=None, R=None, why=None)
        active, fill = False, None
        for t in range(conf + 1, min(conf + 1 + KV_VALID, n + 1)):
            if cancel is not None and t > cancel and t <= n:
                s.update(status="anulada", why="el impulso hizo un extremo nuevo: la orden se recalcula", exit=idx[cancel])
                break
            want = ok_for(t) if t <= n else False
            if want != active:     # se decide al cierre del dia t-1
                s["events"].append(("on" if want else "off", idx[t - 1]))
                active = want
            if t >= n:
                break
            if (up and l[t] <= stop) or ((not up) and h[t] >= stop):
                s.update(status="anulada", why="el precio rompió el origen del impulso", exit=idx[t])
                break
            if (up and h[t] >= b[2] + 0.5 * leg) or ((not up) and l[t] <= b[2] - 0.5 * leg):
                s.update(status="anulada", why="el precio siguió sin retroceder", exit=idx[t])
                break
            if (l[t] <= entry) if up else (h[t] >= entry):
                if active:
                    fill = t
                else:
                    s.update(status="anulada", why="el precio llegó con el RSI fuera de su franja", exit=idx[t])
                break
        else:
            if conf + KV_VALID < n and fill is None:
                s.update(status="anulada", why="caducó sin ejecutarse", exit=idx[conf + KV_VALID])
        if fill is None:
            out.append(s)
            if s["status"] != "anulada":
                busy = n
            else:
                busy = conf
            continue
        s.update(status="abierta", fill=idx[fill])
        x = None
        for t in range(fill, min(fill + KV_HOLD, n)):
            if (l[t] <= stop) if up else (h[t] >= stop):
                s.update(R=-1.0, exit=idx[t], why="SL")
                x = t
                break
            if t > fill and ((h[t] >= s["tp"]) if up else (l[t] <= s["tp"])):
                s.update(R=g["rr"], exit=idx[t], why="TP")
                x = t
                break
        if x is None and fill + KV_HOLD <= n - 1:
            x = fill + KV_HOLD - 1
            s.update(R=(c[x] - entry) * sg / s["risk"], exit=idx[x], why="tiempo máximo (60 velas diarias)")
        if s["R"] is not None:
            s["R"] -= 2 * g["cost"] * entry / s["risk"]
            s["status"] = "cerrada"
            busy = x
        else:
            busy = n
        out.append(s)
    return out


gold_setups = kevin_setups


def kevin_fetch(g):
    d = _fetch_raw(g["symbol"])
    return d[d.index + g["close_after"] <= pd.Timestamp.now(tz="UTC")]


def gold_fetch():
    d = _fetch_raw(GOLD["symbol"])
    return d[d.index + pd.Timedelta(hours=17) <= pd.Timestamp.now(tz="UTC")]   # el futuro cierra a las 17:00 NY


def msg_kevin(kind, s, g=GOLD):
    name = "%s (método Kevin)" % g["name"]
    ic = g["icon"]
    rr = g["rr"]
    lado = "🟢 COMPRA" if s["up"] else "🔴 VENTA"
    if kind == "on":
        return sm.with_line("\n".join([
            "%s %s (simulado)" % (ic, name), "",
            "Pon la orden limitada: %s en %s" % (lado, num(s["entry"])),
            "SL %s · TP %s (%d:1)" % (num(s["stop"]), num(s["tp"]), rr),
            "En tu CFD: SL a %s y TP a %s del precio de entrada" % (num(s["risk"]), num(rr * s["risk"])),
            ("Para arriesgar %.0f €: %s %s (unos %s $ de posición)" % (
                RISK_EUR * ESCALA, num(RISK_EUR * ESCALA / s["risk"], 4), g["name"], num(RISK_EUR * ESCALA / s["risk"] * s["entry"], 0))
             if g["name"] != "ORO" else
             "Para arriesgar %.0f € usa %s € por %s" % (RISK_EUR * ESCALA, num(RISK_EUR * ESCALA / s["risk"], 2), g["unit"])),
            "",
            "Por qué: impulso dominante a favor del RSI 21 diario; entrada en el 50 %% de la 'cajita' con el RSI "
            "en su franja 45-55. Histórico: %s. Solo en demo." % g["hist"],
        ]), 1 if s["up"] else -1, mkt=g["name"])
    if kind == "off":
        return "%s %s · ⏸️ Quita la orden de %s en %s: el RSI ha salido de su franja. Te aviso si vuelve." % (
            ic, name, "compra" if s["up"] else "venta", num(s["entry"]))
    if kind == "fill":
        return "%s %s · ✅ Orden ejecutada a %s (%s). SL %s · TP %s." % (
            ic, name, num(s["entry"]), day(s["fill"]), num(s["stop"]), num(s["tp"]))
    if kind == "cancel":
        return "%s %s · ⛔ Orden anulada: %s. Si la tenías puesta, quítala." % (ic, name, s["why"])
    icon = "🎯" if s["R"] > 0 else "🛑"
    return "%s %s · %s Operación cerrada por %s: %s R (%s)." % (
        ic, name, icon, s["why"], ("%+.2f" % s["R"]).replace(".", ","), day(s["exit"]))


msg_gold = msg_kevin


# ------------------------------------------------------------------ avisos
SIMPLE = os.environ.get("ALERTAS_DETALLADAS", "") != "1"   # alertas de una línea (cuenta virtual)


def _ksend(kind, s, g):
    """Modo sencillo: solo 'entra' (orden ejecutada) y 'se cierra'; las órdenes pendientes no se avisan."""
    if not SIMPLE:
        return send(msg_kevin(kind, s, g))
    lado = "🟢 compra" if s["up"] else "🔴 venta"
    if kind == "fill":
        import rupturas_bot as rb   # aviso de entrada con hora, precio, SL y TP (dic. 2026)
        return send(rb.entrada(g["icon"], g["name"], "Kevin", 1 if s["up"] else -1, s["entry"], s["fill"], s["stop"],
                               float(s["tp"]), 10.0))
    if kind == "close":
        return send("📒 %s Cerrada en tu cuenta virtual: %s de %s %s · Kevin (%s): %s R ≈ %s €." % (
            "🎯" if s["R"] > 0 else "🛑", lado, g["icon"], g["name"], s["why"], ("%+.2f" % s["R"]).replace(".", ","),
            ("%+.2f" % (s["R"] * 10)).replace(".", ",")))
    return True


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
    return sm.with_line("\n".join([
        "📈 Impulso dominante diario · %s (simulado)" % name,
        "",
        "Nueva orden: %s" % lado,
        "Entrada %s · SL %s · TP %s (2:1) en el índice" % (num(s["entry"]), num(s["stop"]), num(s["tp"])),
        "En tu CFD: SL a %s puntos y TP a %s puntos de la entrada" % (num(s["risk"]), num(RR * s["risk"])),
        "Para arriesgar %.0f € usa %s € por punto" % (RISK_EUR * ESCALA, num(RISK_EUR * ESCALA / s["risk"], 2)),
        "Válida hasta el %s si no se ejecuta antes." % day(s["until"]),
        "",
        "Por qué: impulso que rompió la estructura a favor de la tendencia; se entra en su retroceso del 61,8 %.",
        "Histórico en índices de EE. UU.: +0,17 a +0,27 R por operación. Solo en demo.",
    ]), 1 if s["up"] else -1, mkt=name)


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
    ap.add_argument("--csv", nargs="+", metavar="CSV",
                    help="solo para pruebas: archivos de velas diarias en vez de Yahoo")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🥇 Prueba: el bot del método de Kevin (oro, BTC, ETH y SOL) funciona.") else 1)
    data = {}
    for k, (name, sym) in enumerate(MARKETS.items()):
        try:
            data[name] = from_csv(a.csv[k]) if a.csv else fetch(sym)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (name, str(e)[:80]))
    kdata = {}
    for k, g in enumerate(KEVIN):
        try:
            if a.csv:
                if 4 + k < len(a.csv):
                    kdata[g["name"]] = from_csv(a.csv[4 + k])
            else:
                kdata[g["name"]] = kevin_fetch(g)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (g["name"], str(e)[:80]))
    if a.backtest:
        for g in KEVIN:
            kd = kdata.get(g["name"])
            if kd is None:
                continue
            r = np.array([s["R"] for s in kevin_setups(kd, g) if s["status"] == "cerrada" and s["fill"] >= kd.index[201]])
            print("%-13s %d operaciones, acierto %.0f %%, media %+.2f R, total %+.1f R" % (
                g["name"] + " (Kevin)", len(r), (r > 0).mean() * 100, r.mean(), r.sum()))
        for name, d in data.items():
            r = np.array([s["R"] for s in setups(d) if s["status"] == "cerrada" and s["fill"] >= d.index[min(201, len(d) - 1)]])
            print("%-13s %d operaciones, acierto %.0f %%, media %+.2f R, total %+.1f R" % (
                name, len(r), (r > 0).mean() * 100, r.mean(), r.sum()))
        return
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first:
        send("🥇 Bot del método de Kevin en marcha (simulado): oro, BTC, ETH y SOL en velas diarias. "
             "Te avisaré de cuándo poner y quitar cada orden limitada, de su ejecución y de su cierre.")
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
    for g in KEVIN:
        kd = kdata.get(g["name"])
        if kd is None:
            continue
        for s in kevin_setups(kd, g):
            if s["placed"] + g["close_after"] < start:
                continue
            k = g["name"] + "|" + s["key"]
            ev = [("%s|%s|%s" % (kind, k, w.strftime("%Y-%m-%d")), kind) for kind, w in s["events"]
                  if w + g["close_after"] >= start]
            if s["fill"] is not None:
                ev.append(("f|" + k, "fill"))
            if s["status"] == "anulada" and any(kind == "on" for kind, _ in s["events"]):
                ev.append(("x|" + k, "cancel"))     # solo si llegaste a tener la orden puesta
            if s["status"] == "cerrada":
                ev.append(("c|" + k, "close"))
                rows.append({"indice": g["name"] + " (Kevin)", "orden": s["placed"].date(), "lado": "compra" if s["up"] else "venta",
                             "entrada": round(s["entry"], 2), "sl": round(s["stop"], 2), "tp": round(s["tp"], 2),
                             "ejecutada": s["fill"].date(), "cierre": s["exit"].date(), "motivo": s["why"],
                             "R": round(s["R"], 3)})
            for key, kind in ev:
                if key not in sent and _ksend(kind, s, g):
                    sent.add(key)
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada: %s" % ", ".join("%s hasta %s" % (n, d.index[-1].date()) for n, d in data.items()))


if __name__ == "__main__":
    main()
