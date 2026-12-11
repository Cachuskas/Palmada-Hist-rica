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
]
STRATS = [s for s in pb.STRATS if s[0][:2] in ("S1", "S5")]
HOLD = 48
STATE, TRADES = "rupturas_state.json", "rupturas_trades.csv"
RISK_EUR = 10.0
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
    res = {}
    for name, keys, rr, am, _ in STRATS:
        sg = pb.signal(d, keys)
        res[name] = pb.simulate(d, up, down, sg, rr, am, 0, warm, fee=cost, slip=0.0, hold=HOLD) + (rr, am)
    return d, res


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


def size_line(mkt, dist, price):
    if mkt in ("BTC", "SOL"):
        q = RISK_EUR / dist
        return "Para arriesgar %.0f €: %s %s (unos %s $ de posición)" % (RISK_EUR, num(q, 4), mkt, num(q * price, 0))
    return "Para arriesgar %.0f € usa %s € por punto" % (RISK_EUR, num(RISK_EUR / dist, 2))


def msg_signal(mkt, icon, strat, p, rr):
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    dist = p["stop_dist"]
    ref = p["ref_price"]
    return "\n".join([
        "%s Ruptura diaria · %s (simulado)" % (icon, mkt),
        "",
        "Señal %s: %s a mercado en la próxima apertura" % (strat.split()[0], lado),
        "SL a %s y TP a %s de tu precio de entrada (%d:1)" % (num(dist), num(rr * dist), rr),
        "Referencia con el cierre (%s): SL ≈ %s · TP ≈ %s" % (
            num(ref), num(ref - p["dir"] * dist), num(ref + p["dir"] * rr * dist)),
        size_line(mkt, dist, ref),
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
        sys.exit(0 if send("📊 Prueba: el bot de rupturas diarias (índices, oro, BTC y SOL) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first and not a.backtest:
        send("📊 Bot de rupturas diarias en marcha (simulado): Nasdaq, S&P 500, Russell, Dow, oro, BTC y SOL "
             "con tus estrategias S1 y S5. Te avisaré de cada señal, entrada y cierre después del cierre diario.")
    rows = []
    for k, (mkt, sym, cost, close_after, icon) in enumerate(MARKETS):
        try:
            raw = from_csv(a.csv[k]) if a.csv else fetch(sym, close_after)
            d, res = run(raw, cost)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        for strat, (trades, pending, rr, am) in res.items():
            closed = [t for t in trades if t["status"] == "cerrada"]
            if a.backtest:
                r = np.array([t["R"] for t in closed])
                h = len(r) // 2
                print("%-13s %s: %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                    mkt, strat[:2], len(r), (r > 0).mean() * 100, r.mean(), r[:h].mean(), r[h:].mean()))
                continue
            base = "%s|%s|" % (mkt, strat[:2])
            if pending and pending["signal_bar"] + close_after >= start:
                key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
                if key not in sent and send(msg_signal(mkt, icon, strat, pending, rr)):
                    sent.add(key)
            for t in trades:
                if t["signal_bar"] + close_after < start:
                    continue
                kb = base + t["signal_bar"].strftime("%Y-%m-%d")
                if "s|" + kb not in sent:      # la senal llego sin avisar (p. ej. una pasada perdida): avisa igual
                    if send(msg_signal(mkt, icon, strat, dict(dir=t["dir"], stop_dist=abs(t["entry"] - t["stop"]),
                                                              ref_price=t["entry"], signal_bar=t["signal_bar"]), rr)):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and send(msg_entry(mkt, icon, strat, t)):
                    sent.add("e|" + kb)
                if t["status"] == "cerrada":
                    if "c|" + kb not in sent and send(msg_close(mkt, icon, strat, t)):
                        sent.add("c|" + kb)
                    rows.append({"mercado": mkt, "estrategia": strat[:2], "lado": "compra" if t["dir"] == 1 else "venta",
                                 "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 2),
                                 "sl": round(t["stop"], 2), "tp": round(t["tp"], 2), "cierre": t["exit_bar"].date(),
                                 "motivo": t["motivo"], "R": round(t["R"], 3)})
    if a.backtest:
        return
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
