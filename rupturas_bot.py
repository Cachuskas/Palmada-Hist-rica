"""
Bot SIMULADO de RUPTURAS en velas DIARIAS -> Telegram.

Son tus estrategias del bot de cripto (mismo codigo: backtest.py, search.py y el motor de paper_bot.py),
pero en velas diarias, que es donde mejor funcionan:
  S1 Ruptura ATR (RR 3, stop 1 ATR)  ·  S5 Keltner + ATR (RR 3, stop 3 ATR)
  Filtro de tendencia semanal (el mismo de search.py). Entrada en la apertura de la vela siguiente a la senal.
  Cierre forzoso a las 48 velas. Una operacion a la vez por estrategia y mercado.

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
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt   # noqa: F401  (lo usa search/paper_bot)
import paper_bot as pb
import search as se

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
]
CRYPTO = ("BTC", "SOL", "XRP", "BNB")
STOCKS = ("APPLE", "AMAZON", "NVIDIA")
STRATS = [s for s in pb.STRATS if s[0][:2] in ("S1", "S5")]

# ------------------------------------------------------------------ CONFLUENCIA (3 estrategias)
# La ruptura manda; el impulso dominante y el RSI 21 de Kevin deciden cuanto arriesgar.
# 14 mercados, 2020-hoy: con confluencia +0,52 R por operacion; sin ella +0,19 R.
# 1,5 % con confluencia y 0,5 % sin ella: mismo riesgo medio que el 1 % fijo, ~+28 % de ganancia esperada.
RISK_CONF, RISK_NORMAL = 15.0, 5.0      # euros con una cuenta de 1000 €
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


def run(raw, cost):
    d, up, down, warm = se.prepare(raw, 1440)
    conf = confluence(d)
    res = {}
    for name, keys, rr, am, _ in STRATS:
        sg = pb.signal(d, keys)
        res[name] = pb.simulate(d, up, down, sg, rr, am, 0, warm, fee=cost, slip=0.0, hold=HOLD) + (rr, am)
    return d, res, conf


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


def size_line(mkt, dist, price, risk=RISK_EUR):
    if mkt in STOCKS:
        q = risk / dist
        return "Para arriesgar %.0f €: %s acciones (unos %s $ de posición)" % (risk, num(q, 2), num(q * price, 0))
    if mkt in CRYPTO:
        q = risk / dist
        return "Para arriesgar %.0f €: %s %s (unos %s $ de posición)" % (risk, num(q, 4), mkt, num(q * price, 0))
    return "Para arriesgar %.0f € usa %s € por punto" % (risk, num(risk / dist, 2))


def msg_signal(mkt, icon, strat, p, rr, conf=False):
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    dist = p["stop_dist"]
    ref = p["ref_price"]
    risk = RISK_CONF if conf else RISK_NORMAL
    return "\n".join([
        "%s Ruptura diaria · %s (simulado)" % (icon, mkt),
        ("⭐ CONFLUENCIA: impulso dominante y RSI 21 a favor → arriesga %.0f € (1,5 %%)" % risk) if conf else
        ("Normal: sin confluencia → arriesga %.0f € (0,5 %%)" % risk),
        "",
        "Señal %s: %s a mercado en la próxima apertura" % (strat.split()[0], lado),
        "SL a %s y TP a %s de tu precio de entrada (%d:1)" % (num(dist), num(rr * dist), rr),
        "Referencia con el cierre (%s): SL ≈ %s · TP ≈ %s" % (
            num(ref), num(ref - p["dir"] * dist), num(ref + p["dir"] * rr * dist)),
        size_line(mkt, dist, ref, risk),
        "Si no toca nada, se cierra a las 48 velas diarias.",
        "",
        "Por qué: %s; a favor de la tendencia semanal. Histórico diario de tus rupturas en %s: positivo en las dos "
        "mitades. Solo en demo." % (
            "el precio ha roto su rango de volatilidad (ATR)" if strat.startswith("S1")
            else "el precio ha roto el canal de Keltner con volatilidad al alza", mkt),
    ])


def msg_entry(mkt, icon, strat, t):
    return "%s %s · %s ✅ Entrada simulada a %s (apertura del %s). SL %s · TP %s." % (
        icon, mkt, strat.split()[0], num(t["entry"]), t["entry_bar"].strftime("%d/%m"), num(t["stop"]), num(t["tp"]))


def msg_close(mkt, icon, strat, t):
    why = {"stop": "SL", "objetivo": "TP", "tiempo": "tiempo máximo (48 velas)"}.get(t["motivo"], t["motivo"])
    return "%s %s · %s %s Operación cerrada por %s: %s R (%s)." % (
        icon, mkt, strat.split()[0], "🎯" if t["R"] > 0 else "🛑", why,
        ("%+.2f" % t["R"]).replace(".", ","), t["exit_bar"].strftime("%d/%m"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📊 Prueba: el bot de rupturas diarias (14 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first and not a.backtest:
        send("📊 Bot de rupturas diarias en marcha (simulado): Nasdaq, S&P 500, Russell, Dow, oro, plata, cobre, "
             "BTC, SOL, XRP, BNB, Apple, Amazon y Nvidia "
             "con tus estrategias S1 y S5. Te avisaré de cada señal, entrada y cierre después del cierre diario.")
    rows = []
    global BT
    BT = []
    for k, (mkt, sym, cost, close_after, icon) in enumerate(MARKETS):
        try:
            raw = from_csv(a.csv[k]) if a.csv else fetch(sym, close_after)
            d, res, cf = run(raw, cost)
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
                      "confluencia %d ops %+.2f R · normal %d ops %+.2f R" % (
                          mkt, strat[:2], len(r), (r > 0).mean() * 100, r.mean(), r[:h].mean(), r[h:].mean(),
                          isc.sum(), r[isc].mean() if isc.any() else 0, (~isc).sum(), r[~isc].mean() if (~isc).any() else 0))
                for t, c_ in zip(closed, isc):
                    BT.append((t["entry_bar"], t["R"], c_))
                continue
            base = "%s|%s|" % (mkt, strat[:2])
            if pending and pending["signal_bar"] + close_after >= start:
                key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
                pc = cf.get(pending["signal_bar"], 0) == pending["dir"]
                if key not in sent and send(msg_signal(mkt, icon, strat, pending, rr, pc)):
                    sent.add(key)
            for t in trades:
                if t["signal_bar"] + close_after < start:
                    continue
                kb = base + t["signal_bar"].strftime("%Y-%m-%d")
                tc = cf.get(t["signal_bar"], 0) == t["dir"]
                if "s|" + kb not in sent:      # la senal llego sin avisar (p. ej. una pasada perdida): avisa igual
                    if send(msg_signal(mkt, icon, strat, dict(dir=t["dir"], stop_dist=abs(t["entry"] - t["stop"]),
                                                              ref_price=t["entry"], signal_bar=t["signal_bar"]), rr, tc)):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and send(msg_entry(mkt, icon, strat, t)):
                    sent.add("e|" + kb)
                if t["status"] == "cerrada":
                    if "c|" + kb not in sent and send(msg_close(mkt, icon, strat, t)):
                        sent.add("c|" + kb)
                    rows.append({"mercado": mkt, "estrategia": strat[:2], "lado": "compra" if t["dir"] == 1 else "venta",
                                 "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 2),
                                 "sl": round(t["stop"], 2), "tp": round(t["tp"], 2), "cierre": t["exit_bar"].date(),
                                 "motivo": t["motivo"], "R": round(t["R"], 3), "confluencia": bool(tc),
                                 "riesgo_eur": RISK_CONF if tc else RISK_NORMAL,
                                 "resultado_eur": round(t["R"] * (RISK_CONF if tc else RISK_NORMAL), 2)})
    if a.backtest:
        if BT:
            b = pd.DataFrame(BT, columns=["t", "R", "c"])
            for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
                fixed = x.R.sum() * RISK_EUR
                sized = (x.R * np.where(x.c, RISK_CONF, RISK_NORMAL)).sum()
                print("%s: confluencia %+.2f R (%d) · normal %+.2f R (%d) · 1 %% fijo %+.0f € · por confluencia %+.0f € (%+.0f %%)" % (
                    lab, x.R[x.c].mean(), x.c.sum(), x.R[~x.c].mean(), (~x.c).sum(), fixed, sized, (sized / fixed - 1) * 100))
        return
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
