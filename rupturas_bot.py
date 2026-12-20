"""
Bot SIMULADO de RUPTURAS en velas DIARIAS -> Telegram.

Son tus estrategias del bot de cripto (mismo codigo: backtest.py, search.py y el motor de paper_bot.py),
pero en velas diarias, que es donde mejor funcionan:
  S1 Ruptura ATR (stop inicial 1 ATR)  ·  S5 Keltner + ATR (stop inicial 3 ATR)
  Filtro de tendencia semanal (el mismo de search.py). Entrada en la apertura de la vela siguiente a la senal.
  SALIDA (dic. 2026): sin TP; stop dinamico a 3 ATR del mejor cierre (solo se mueve a favor), max. 120 velas.
  Con TP fijo 3:1 ganaba +0,36 R por operacion en los 14 mercados; con stop dinamico +0,62 R (2020-hoy +0,68 R).
  Una operacion a la vez por estrategia y mercado.

Resultados historicos en velas diarias (S1-S5, costes incluidos; media por operacion y mitades):
  Nasdaq +0,37 R (0,40/0,35) · S&P 500 +0,25 (0,18/0,31) · Russell +0,33 (0,48/0,17) · Dow +0,18 (0,12/0,24)
  BTC +0,50 (0,60/0,41) · SOL +0,38 (0,45/0,33) · Oro +0,31 (0,49/0,13)   — S1 y S5 son las mas regulares.
  Ampliado con XRP, BNB, plata, cobre, Apple, Amazon y Nvidia (S1+S5 positivos en las dos mitades).
  Prueba honesta: los mercados elegidos solo con datos hasta 2019 ganaron +0,25 R por operacion de 2020 a hoy
  (963 operaciones). La lista completa, 2020-hoy: ~100 operaciones/ano, 39 % de acierto, +0,39 R de media,
  todos los anos positivos, peor caida -21 R, peor racha 13 perdidas seguidas.

Uso:
  python rupturas_bot.py              # una pasada
  python rupturas_bot.py --test       # mensaje de prueba a Telegram
  python rupturas_bot.py --backtest   # resultado con los datos descargados
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt   # noqa: F401  (lo usa search/paper_bot)
import paper_bot as pb
import search as se
import semaforo as sm  # semáforo 0-4 (solo informativo)

MARKETS = [  # nombre, simbolo Yahoo, coste por lado, cierre de la vela diaria respecto a su marca de tiempo
    ("NASDAQ 100", "^NDX", 0.00008, pd.Timedelta(hours=6, minutes=35), "📊"),
    ("S&P 500", "^GSPC", 0.00008, pd.Timedelta(hours=6, minutes=35), "📊"),
    ("RUSSELL 2000", "^RUT", 0.00008, pd.Timedelta(hours=6, minutes=35), "📊"),
    ("DOW JONES", "^DJI", 0.00008, pd.Timedelta(hours=6, minutes=35), "📊"),
    ("ORO", "GC=F", 0.00008, pd.Timedelta(hours=17), "🥇"),
    ("BTC", "BTC-USD", 0.0011, pd.Timedelta(hours=24), "🟠"),
    ("SOL", "SOL-USD", 0.0011, pd.Timedelta(hours=24), "🟣"),
    ("XRP", "XRP-USD", 0.0011, pd.Timedelta(hours=24), "🔵"),
    ("BNB", "BNB-USD", 0.0011, pd.Timedelta(hours=24), "🟡"),
    ("PLATA", "SI=F", 0.0001, pd.Timedelta(hours=17), "🥈"),
    ("COBRE", "HG=F", 0.0001, pd.Timedelta(hours=17), "🟤"),
    ("APPLE", "AAPL", 0.0005, pd.Timedelta(hours=6, minutes=35), "🍎"),
    ("AMAZON", "AMZN", 0.0005, pd.Timedelta(hours=6, minutes=35), "📦"),
    ("NVIDIA", "NVDA", 0.0005, pd.Timedelta(hours=6, minutes=35), "🟩"),
    # dic. 2026: NIKKEI 225 quitado. La apertura del índice en Yahoo es falsa (recoge solo ~40 % del hueco real
    # frente al futuro), así que su beneficio en el backtest era casi todo irreal; sin él la cuenta real mejora.
    ("IBEX 35", "^IBEX", 0.00008, pd.Timedelta(hours=8, minutes=35), "🇪🇸"),      # 9:00-17:30 Madrid
    ("DAX", "^GDAXI", 0.00008, pd.Timedelta(hours=8, minutes=35), "🇩🇪"),         # 9:00-17:30 Fráncfort
]
CRYPTO = ("BTC", "SOL", "XRP", "BNB")
# Solo compras en indices y acciones (dic. 2026): en 1995-hoy las ventas de los bots diarios en estos mercados
# perdian de media (-0,10 R) y quitarlas subio el ratio ganancia/caida de la cartera de 1,37 a 1,83
# (mejora en 1995-2010 y en 2011-hoy). En metales y cripto se siguen haciendo ventas.
LONG_ONLY = {"NASDAQ 100", "S&P 500", "RUSSELL 2000", "DOW JONES", "APPLE", "AMAZON", "NVIDIA",
             "NIKKEI 225", "IBEX 35", "DAX", "MICROSOFT", "TESLA"}


def allowed(mkt, dirn):
    """False para ventas en indices y acciones."""
    return not (int(dirn) == -1 and mkt in LONG_ONLY)


def long_only(mkt, res):
    """Quita de la salida de run() las ventas en indices y acciones."""
    out = {}
    for strat, (trades, pending, rr, am) in res.items():
        out[strat] = ([t for t in trades if allowed(mkt, t["dir"])],
                      pending if (not pending or allowed(mkt, pending["dir"])) else None, rr, am)
    return out
STOCKS = ("APPLE", "AMAZON", "NVIDIA")
STRATS = [s for s in pb.STRATS if s[0][:2] in ("S1", "S5")]

# ------------------------------------------------------------------ CONFLUENCIA (3 estrategias)
# La ruptura manda; el impulso dominante y el RSI 21 de Kevin deciden cuanto arriesgar.
# 14 mercados, 2020-hoy: con confluencia +0,52 R por operacion; sin ella +0,19 R.
# 1,5 % con confluencia y 0,5 % sin ella: mismo riesgo medio que el 1 % fijo, ~+28 % de ganancia esperada.
RISK_CONF, RISK_NORMAL = 7.5, 2.5       # euros con una cuenta de 1000 € (la mitad desde que hay bot de soportes)
K_PIV, MIN_ATR, DOM = 3, 2.0, 1.5


def _atr_w(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean().values


def impulse_state(d):
    """+1/-1 = direccion del ultimo impulso dominante confirmado y aun vivo (su origen sin romper); 0 = ninguno."""
    h, l, n = d.high.values, d.low.values, len(d)
    a = _atr_w(d)
    piv = []
    for i in range(K_PIV, n - K_PIV):
        if h[i] == h[i - K_PIV:i + K_PIV + 1].max():
            piv.append((i, "H", h[i]))
        if l[i] == l[i - K_PIV:i + K_PIV + 1].min():
            piv.append((i, "L", l[i]))
    piv.sort()
    alt = []
    for p in piv:
        if alt and alt[-1][1] == p[1]:
            if (p[1] == "H" and p[2] > alt[-1][2]) or (p[1] == "L" and p[2] < alt[-1][2]):
                alt[-1] = p
        else:
            alt.append(p)
    imps = []
    for j in range(3, len(alt)):
        o_, b = alt[j - 1], alt[j]
        corr, leg, i = abs(alt[j - 2][2] - alt[j - 1][2]), abs(b[2] - o_[2]), b[0]
        if i + K_PIV >= n or np.isnan(a[i]):
            continue
        up = b[1] == "H"
        bos = b[2] > alt[j - 2][2] if up else b[2] < alt[j - 2][2]
        if bos and leg >= MIN_ATR * a[i] and leg >= DOM * corr:
            imps.append((i + K_PIV, up, o_[2]))
    st = np.zeros(n)
    cur, k = None, 0
    for i in range(n):
        while k < len(imps) and imps[k][0] <= i:
            cur = imps[k]
            k += 1
        if cur is not None and ((cur[1] and l[i] < cur[2]) or ((not cur[1]) and h[i] > cur[2])):
            cur = None
        st[i] = 0 if cur is None else (1 if cur[1] else -1)
    return pd.Series(st, index=d.index)


def rsi21_prev(d):
    x = d.close.diff()
    up = x.clip(lower=0).ewm(alpha=1 / 21, adjust=False).mean()
    dn = (-x.clip(upper=0)).ewm(alpha=1 / 21, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).shift(1)          # RSI del dia anterior ya cerrado


BOOST, CUT, CROSS_DAYS = 2.0, 0.8, 10     # riesgo x2 con cruce de EMAs 12/26 reciente, x0,8 sin el


def ema_cross_recent(d):
    """(up, dn): Series booleanas; True si la EMA 12 cruzó la EMA 26 en esa dirección en las últimas 10 velas
    (incluida la de hoy). Solo usa datos hasta cada vela."""
    e12 = d.close.ewm(span=12, adjust=False).mean()
    e26 = d.close.ewm(span=26, adjust=False).mean()
    x = np.sign(e12 - e26).diff()
    up = (x > 0).astype(int).rolling(CROSS_DAYS, min_periods=1).max().astype(bool)
    dn = (x < 0).astype(int).rolling(CROSS_DAYS, min_periods=1).max().astype(bool)
    return up, dn


def cross_mult(flags, ts, dirn):
    """Multiplicador de riesgo: 2 si hubo cruce de EMAs 12/26 reciente a favor, 0,8 si no."""
    up, dn = flags
    f = (up if dirn == 1 else dn).get(ts, False)
    return BOOST if bool(f) else CUT


def cross_line(mult):
    return ("⭐ Cruce de EMAs 12/26 reciente a favor → riesgo x2" if mult > 1 else
            "Sin cruce de EMAs 12/26 reciente → riesgo x0,8")


def coord_closed(name):
    """Claves de operaciones que el coordinador mandó cerrar antes de tiempo (para no avisar más de ellas)."""
    try:
        return set(json.load(open("coordinador_state.json")).get("closed", {}).get(name, []))
    except Exception:  # noqa: BLE001
        return set()


def confluence(d):
    """Serie +1/-1/0: direccion en la que el impulso dominante Y el RSI 21 de Kevin estan de acuerdo."""
    imp, r = impulse_state(d), rsi21_prev(d)
    return pd.Series(np.where((imp > 0) & (r > 50), 1, np.where((imp < 0) & (r < 50), -1, 0)), index=d.index)
HOLD = 48
STATE, TRADES = "rupturas_state.json", "rupturas_trades.csv"
RISK_EUR = 10.0
BT = []
UA = "Mozilla/5.0"


def fetch(symbol, close_after):
    last = None
    for host in ("query2", "query1"):
        try:
            url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=10y&interval=1d" % (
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
    d = d[d.index + close_after <= pd.Timestamp.now(tz="UTC")]       # solo velas cerradas
    d["volume"] = 0.0
    return d


def from_csv(path):
    d = pd.read_csv(path)
    d.index = pd.to_datetime(d.pop("timestamp"), unit="ms", utc=True)
    d = d[~d.index.duplicated()].sort_index()[["open", "high", "low", "close"]]
    d["volume"] = 0.0
    return d


TRAIL_ATR, MAX_BARS = 3.0, 120
LOOSE_D = (3.0, 6.0)   # dic. 2026: en el DIARIO, al ir +3R el stop dinamico pasa de 3 a 6 ATR (deja correr las grandes)


def trail_engine(d, up, down, sg, am, warm, cost, long_only=False, loose=None):
    """Entrada en la apertura siguiente a la senal. SL inicial = am ATR. Sin TP: el SL persigue al precio a 3 ATR
    del cierre mas favorable (solo se mueve a favor). Maximo 120 velas. Una operacion a la vez.
    Devuelve (operaciones, senal_pendiente)."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a = bt.atr(d, 14).values
    s, lo_ok, sh_ok = sg.values, up.values, down.values
    idx, n, out, i = d.index, len(d), [], warm
    while i < n:
        dirn = 1 if (s[i] == 1 and lo_ok[i]) else (-1 if (s[i] == -1 and sh_ok[i] and not long_only) else 0)
        if not dirn or np.isnan(a[i]):
            i += 1
            continue
        if i == n - 1:      # senal en la ultima vela cerrada: se entra en la proxima apertura
            return out, dict(dir=dirn, stop_dist=am * a[i], ref_price=c[i], signal_bar=idx[i], atr=a[i])
        e = i + 1
        entry, risk = o[e], am * a[i]
        stop = entry - dirn * risk
        best, x, R, why = entry, None, None, None
        for t in range(e, min(e + MAX_BARS, n)):
            if (l[t] <= stop) if dirn == 1 else (h[t] >= stop):
                R, x = (stop - entry) * dirn / risk, t
                why = "stop dinámico" if (stop - (entry - dirn * risk)) * dirn > 1e-9 else "stop inicial"
                break
            best = max(best, c[t]) if dirn == 1 else min(best, c[t])
            tr_ = loose[1] if (loose and (best - entry) * dirn >= loose[0] * risk) else TRAIL_ATR
            new = best - dirn * tr_ * a[t]
            stop = max(stop, new) if dirn == 1 else min(stop, new)
        t_ = dict(signal_bar=idx[i], entry_bar=idx[e], dir=dirn, entry=entry, stop=entry - dirn * risk,
                  cur_stop=stop, risk=risk, atr=a[i], status="abierta", exit_bar=None, R=None, motivo=None,
                  open_R=(c[-1] - entry) * dirn / risk)
        if R is None and e + MAX_BARS <= n:
            x = e + MAX_BARS - 1
            R, why = (c[x] - entry) * dirn / risk, "tiempo máximo (120 velas)"
        if R is not None:
            t_.update(status="cerrada", exit_bar=idx[x], R=R - 2 * cost * entry / risk, motivo=why)
            out.append(t_)
            i = x + 1
            continue
        out.append(t_)       # sigue abierta
        return out, None
    return out, None


def run(raw, cost):
    d, up, down, warm = se.prepare(raw, 1440)
    conf = confluence(d)
    res = {}
    for name, keys, rr, am, _ in STRATS:
        sg = pb.signal(d, keys)
        res[name] = trail_engine(d, up, down, sg, am, warm, cost, loose=LOOSE_D) + (rr, am)
    return d, res, conf


# ------------------------------------------------------------------ avisos
def send(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print(text + "\n")
    if not token or not chat:
        print("  (faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID: no se envia)")
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    for intento in range(4):   # dic. 2026: si Telegram dice "demasiados mensajes seguidos" (429), espera y reintenta
        try:
            time.sleep(1.1)        # Telegram admite ~1 mensaje por segundo en un mismo chat
            with urllib.request.urlopen(urllib.request.Request(
                    "https://api.telegram.org/bot%s/sendMessage" % token, data=data), timeout=30) as r:
                return r.status == 200
        except urllib.error.HTTPError as ex:
            if ex.code == 429 and intento < 3:
                try:
                    espera = int(json.loads(ex.read().decode())["parameters"]["retry_after"])
                except Exception:  # noqa: BLE001
                    espera = 5
                print("  (Telegram pide esperar %d s)" % espera)
                time.sleep(min(espera, 60) + 1)
                continue
            print("  (no pude enviar a Telegram: %s)" % str(ex)[:100])
            return False
        except Exception as ex:  # noqa: BLE001
            print("  (no pude enviar a Telegram: %s)" % str(ex)[:100])
            return False
    return False


def num(x, dec=None):
    if dec is None:      # decimales segun el tamano del precio (XRP 0,9123 · plata 31,25 · Nasdaq 21.345,6)
        dec = 4 if abs(x) < 10 else (2 if abs(x) < 1000 else 1)
    return ("{:,.%df}" % dec).format(x).replace(",", "X").replace(".", ",").replace("X", ".")


# ALERTAS SENCILLAS (dic. 2026): por defecto solo una línea por operación (entra / se cierra en tu cuenta virtual).
# Para volver a las alertas largas con instrucciones de MT5, pon la variable de entorno ALERTAS_DETALLADAS=1.
SIMPLE = os.environ.get("ALERTAS_DETALLADAS", "") != "1"


def _lado(dirn):
    return "🟢 compra" if int(dirn) == 1 else "🔴 venta"


def nota_nueva(icon, mkt, bot, dirn, risk=None, cuando="entra en la próxima apertura"):
    risk = risk * CRECE if risk else risk
    return "📒 Nueva operación en tu cuenta virtual: %s de %s %s · %s%s · %s." % (
        _lado(dirn), icon, mkt, bot, (" · riesgo %s €" % num(risk, 2 if risk < 2 else 1)) if risk else "", cuando)


def nota_cerrada(icon, mkt, bot, dirn, R, risk=None, motivo=None):
    risk = risk * CRECE if risk else risk
    eur = (" ≈ %s €" % ("%+.2f" % (R * risk)).replace(".", ",")) if risk else ""
    return "📒 %s Cerrada en tu cuenta virtual: %s de %s %s · %s%s: %s R%s." % (
        "🎯" if R > 0 else "🛑", _lado(dirn), icon, mkt, bot, (" (%s)" % motivo) if motivo else "",
        ("%+.2f" % R).replace(".", ","), eur)


_DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def hora_entrada(cuando, intradia=False):
    """Cuándo entró. En velas de horas (cripto): día y hora de Madrid. En velas diarias: el día de la apertura."""
    if isinstance(cuando, str):
        return cuando
    t = pd.Timestamp(cuando)
    if intradia:
        m = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert("Europe/Madrid")
        return "el %s %s a las %s (hora de Madrid)" % (_DIAS[m.dayofweek], m.strftime("%d/%m"), m.strftime("%H:%M"))
    return "en la apertura del %s %s" % (_DIAS[t.dayofweek], t.strftime("%d/%m"))


def entrada(icon, mkt, bot, dirn, precio, cuando, sl, tp=None, risk=None, intradia=False, extra=None):
    """Aviso de entrada (dic. 2026, se manda también en modo sencillo): cuándo entró, a qué precio, SL y TP."""
    risk = risk * CRECE if risk else risk
    L = ["✅ Entrada en tu cuenta virtual: %s de %s %s · %s" % (_lado(dirn), icon, mkt, bot),
         "🕐 Entró %s a ~%s" % (hora_entrada(cuando, intradia), num(precio)),
         "🛑 SL: %s" % num(sl),
         "🎯 TP: %s" % (num(tp) if isinstance(tp, (int, float, np.floating)) else
                        (tp or "sin objetivo fijo (stop dinámico: se mueve a tu favor y deja correr la ganancia)"))]
    if risk:
        L.append("💶 Riesgo: %s €" % num(risk, 2 if risk < 2 else 1))
    if extra:
        L.append(extra)
    if intradia and not isinstance(cuando, str):
        t = pd.Timestamp(cuando)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        mins = int((pd.Timestamp.now(tz="UTC") - t).total_seconds() // 60)
        if mins >= 15:
            L.append("⏱️ Este aviso llega %s después de la entrada (GitHub va con retraso)" % (
                "%d min" % mins if mins < 120 else "%d h %02d min" % (mins // 60, mins % 60)))
    return "\n".join(L)


def ssend(full, short):
    """Manda la alerta larga, o en modo sencillo la corta (None = nada, pero se da por avisada)."""
    if SIMPLE:
        return True if short is None else send(short)
    return send(full)


def _escala():
    """Capital real de tu cuenta (archivo cuenta.json, p. ej. {"capital": 10000}). Los bots se miden con una cuenta de
    1.000 €; los avisos multiplican el riesgo y el tamaño por capital/1000. La cuenta virtual del resumen sigue en 1.000 €."""
    try:   # dic. 2026: también crece o baja con el saldo de la cuenta (cuenta.py)
        import cuenta
        return cuenta.escala()
    except Exception:  # noqa: BLE001
        try:
            return max(float(json.load(open("cuenta.json"))["capital"]) / 1000.0, 0.01)
        except Exception:  # noqa: BLE001
            return 1.0


def _crece():
    try:
        import cuenta
        return cuenta.crecimiento()
    except Exception:  # noqa: BLE001
        return 1.0


ESCALA = _escala()
CRECE = _crece()      # saldo de la cuenta virtual / 1.000: los euros de las notas van en % del saldo


def arriesga(risk):
    """Línea '👉 Arriesga X €' ya escalada a tu capital."""
    if ESCALA == 1.0:
        return "👉 Arriesga %s €" % num(risk, 1)
    return "👉 Arriesga %s € (cuenta de %s €; en la cuenta virtual de 1.000 €: %s €)" % (
        num(risk * ESCALA, 1), num(1000 * ESCALA, 0), num(risk, 2))


def size_line(mkt, dist, price, risk=RISK_EUR):
    risk = risk * ESCALA
    if mkt in STOCKS:
        q = risk / dist
        return "Para arriesgar %s €: %s acciones (unos %s $ de posición)" % (num(risk, 1), num(q, 2), num(q * price, 0))
    if mkt in CRYPTO:
        q = risk / dist
        return "Para arriesgar %s €: %s %s (unos %s $ de posición)" % (num(risk, 1), num(q, 4), mkt, num(q * price, 0))
    return "Para arriesgar %s € usa %s € por punto" % (num(risk, 1), num(risk / dist, 3))


def risk_for(strat, conf, mult):
    """Euros de riesgo: confluencia 7,5 / normal 2,5; en S1 ademas x2 o x0,8 segun el cruce de EMAs."""
    base = RISK_CONF if conf else RISK_NORMAL
    return base * (mult if strat.startswith("S1") else 1.0)


def msg_signal(mkt, icon, strat, p, rr, conf=False, mult=1.0):
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    dist = p["stop_dist"]
    ref = p["ref_price"]
    risk = risk_for(strat, conf, mult)
    lines = ["%s Ruptura diaria · %s (simulado)" % (icon, mkt),
             ("⭐ CONFLUENCIA: impulso dominante y RSI 21 a favor" if conf else "Normal: sin confluencia")]
    if strat.startswith("S1"):
        lines.append(cross_line(mult))
    lines.append(arriesga(risk))
    return sm.with_line("\n".join(lines + [
        "",
        "Señal %s: %s a mercado en la próxima apertura" % (strat.split()[0], lado),
        "SL inicial a %s de tu precio de entrada (referencia con el cierre %s: SL ≈ %s)" % (
            num(dist), num(ref), num(ref - p["dir"] * dist)),
        "Sin TP: stop dinámico a %s (3 ATR) del mejor cierre (a 6 ATR cuando vaya +3R). Te avisaré cuando haya que moverlo," % num(3 * p["atr"]),
        "o usa el trailing stop de MT5 a unos %s puntos." % num(3 * p["atr"], 0),
        size_line(mkt, dist, ref, risk),
        "",
        "Por qué: %s; a favor de la tendencia semanal. Histórico diario de tus rupturas en %s: positivo en las dos "
        "mitades. Solo en demo." % (
            "el precio ha roto su rango de volatilidad (ATR)" if strat.startswith("S1")
            else "el precio ha roto el canal de Keltner con volatilidad al alza", mkt),
    ]), p["dir"], mkt=mkt)


def msg_entry(mkt, icon, strat, t):
    return "%s %s · %s ✅ Entrada simulada a %s (apertura del %s). SL inicial %s · sin TP (stop dinámico)." % (
        icon, mkt, strat.split()[0], num(t["entry"]), t["entry_bar"].strftime("%d/%m"), num(t["stop"]))


def msg_close(mkt, icon, strat, t):
    return "%s %s · %s %s Operación cerrada por %s: %s R (%s)." % (
        icon, mkt, strat.split()[0], "🎯" if t["R"] > 0 else "🛑", t["motivo"],
        ("%+.2f" % t["R"]).replace(".", ","), t["exit_bar"].strftime("%d/%m"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📊 Prueba: el bot de rupturas diarias (17 mercados, stop dinámico) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("📊 Bot de rupturas diarias en marcha (simulado): Nasdaq, S&P 500, Russell, Dow, oro, plata, cobre, "
             "BTC, SOL, XRP, BNB, Apple, Amazon y Nvidia con tus estrategias S1 y S5. Sin TP: stop dinámico a 3 ATR. "
             "Te avisaré de cada señal, entrada y cierre, y en un solo mensaje diario de los stops que haya que mover.")
    rows, BT, moves = [], [], []
    cclosed = coord_closed("rupturas")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(MARKETS):
        try:
            raw = from_csv(a.csv[k]) if a.csv else fetch(sym, close_after)
            d, res, cf = run(raw, cost)
            res = long_only(mkt, res)
            xf = ema_cross_recent(d)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        for strat, (trades, pending, rr, am) in res.items():
            closed = [t for t in trades if t["status"] == "cerrada"]
            if a.backtest:
                r = np.array([t["R"] for t in closed])
                isc = np.array([cf.get(t["signal_bar"], 0) == t["dir"] for t in closed])
                h = len(r) // 2
                print("%-13s %s: %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f) · "
                      "confluencia %+.2f R · normal %+.2f R" % (
                          mkt, strat[:2], len(r), (r > 0).mean() * 100, r.mean(), r[:h].mean(), r[h:].mean(),
                          r[isc].mean() if isc.any() else 0, r[~isc].mean() if (~isc).any() else 0))
                BT += [(t["entry_bar"], t["R"], c_) for t, c_ in zip(closed, isc)]
                continue
            base = "%s|%s|" % (mkt, strat[:2])
            if pending and pending["signal_bar"] + close_after >= start:
                key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
                pc = cf.get(pending["signal_bar"], 0) == pending["dir"]
                pm = cross_mult(xf, pending["signal_bar"], pending["dir"])
                if key not in sent and ssend(msg_signal(mkt, icon, strat, pending, rr, pc, pm),
                                             nota_nueva(icon, mkt, "Rupturas " + strat[:2], pending["dir"], risk_for(strat, pc, pm))):
                    sent.add(key)
            for t in trades:
                if t["signal_bar"] + close_after < start:
                    continue
                kb = base + t["signal_bar"].strftime("%Y-%m-%d")
                tc = cf.get(t["signal_bar"], 0) == t["dir"]
                tm = cross_mult(xf, t["signal_bar"], t["dir"])
                if "s|" + kb not in sent:      # la senal llego sin avisar (p. ej. una pasada perdida): avisa igual
                    p_ = dict(dir=t["dir"], stop_dist=t["risk"], ref_price=t["entry"], signal_bar=t["signal_bar"], atr=t["atr"])
                    if ssend(msg_signal(mkt, icon, strat, p_, rr, tc, tm),
                             nota_nueva(icon, mkt, "Rupturas " + strat[:2], t["dir"], risk_for(strat, tc, tm), "ya ha entrado")):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and send(entrada(icon, mkt, "Rupturas " + strat[:2], t["dir"], t["entry"], t["entry_bar"],
                                                          t["stop"], None, risk_for(strat, tc, tm))):
                    sent.add("e|" + kb)
                if kb in cclosed:          # el coordinador ya te mandó cerrarla
                    stops.pop(kb, None)
                    continue
                if t["status"] == "abierta":
                    prev = stops.get(kb, t["stop"])
                    if abs(t["cur_stop"] - prev) > 1e-9:
                        moves.append((kb, "%s %s %s %s: SL → %s (antes %s) · va %s R" % (
                            icon, mkt, strat[:2], "compra" if t["dir"] == 1 else "venta", num(t["cur_stop"]), num(prev),
                            ("%+.1f" % t["open_R"]).replace(".", ",")), t["cur_stop"]))
                    stops.setdefault(kb, t["stop"])
                else:
                    stops.pop(kb, None)
                    if "c|" + kb not in sent and ssend(msg_close(mkt, icon, strat, t), nota_cerrada(
                            icon, mkt, "Rupturas " + strat[:2], t["dir"], t["R"], risk_for(strat, tc, tm), t["motivo"])):
                        sent.add("c|" + kb)
                    risk_e = risk_for(strat, tc, tm)
                    rows.append({"mercado": mkt, "estrategia": strat[:2], "lado": "compra" if t["dir"] == 1 else "venta",
                                 "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 4),
                                 "sl_inicial": round(t["stop"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                                 "R": round(t["R"], 3), "confluencia": bool(tc), "cruce_emas": tm > 1, "riesgo_eur": risk_e,
                                 "resultado_eur": round(t["R"] * risk_e, 2)})
    if a.backtest:
        if BT:
            b = pd.DataFrame(BT, columns=["t", "R", "c"])
            for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
                fixed = x.R.sum() * RISK_EUR
                sized = (x.R * np.where(x.c, RISK_CONF, RISK_NORMAL)).sum()
                print("%s: %d ops, media %+.2f R · confluencia %+.2f R · normal %+.2f R · 1 %% fijo %+.0f € · "
                      "por confluencia %+.0f €" % (lab, len(x), x.R.mean(), x.R[x.c].mean(), x.R[~x.c].mean(), fixed, sized))
        return
    if moves:
        txt = "🔧 Actualiza tus stops (rupturas diarias, simulado):\n" + "\n".join(m[1] for m in moves)
        if ssend(txt, None):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
