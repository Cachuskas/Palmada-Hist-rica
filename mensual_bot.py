"""
BOT MENSUAL (simulado) -> Telegram. Tus estrategias S1, S5 y maximo/minimo de 12 meses en VELAS MENSUALES.

Pasa el dia 1 de cada mes (y el 2 de reserva, sin repetir avisos), con el mes ya cerrado:
  - Mensual S1: ruptura ATR (como tu S1 diario) en velas mensuales, a favor de la tendencia (EMA 10 meses).
  - Mensual S5: tu S5 diario en velas mensuales, a favor de la tendencia (EMA 10 meses).
  - Mensual 12m: cierre mensual por encima del maximo (o por debajo del minimo) de los ultimos 12 meses.
Entrada en la proxima apertura. Sin TP: stop dinamico mensual (3 ATR mensuales en S1/S5, 5 ATR en 12m).
Solo compras en indices y acciones; en metales y cripto tambien ventas. 7,5 € de riesgo por operacion.

Backtest 1995-hoy (17 mercados, con costes): Mensual 12m +3,86 R por operacion (71 operaciones), Mensual S1
+1,50 R (101), Mensual S5 +1,12 R (53). Unas 7 operaciones al ano, de meses o anos.
Con el resto de bots y el coordinador: peor caida de -845 € a -669 € y ratio ganancia/caida de 1,97 a 2,60
(la mejora viene de 2011-hoy; en 1995-2010 igual). Pocos casos: tomalo como prueba.

Uso:
  python mensual_bot.py              # una pasada
  python mensual_bot.py --test       # mensaje de prueba
  python mensual_bot.py --backtest   # resultados historicos (sin mandar nada)
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb
import max52_bot as mb
import paper_bot as pb
import semaforo as sm  # semáforo 0-4 (solo informativo)

LONG_ONLY_ALL = True   # dic. 2026: solo compras en todos los mercados (ratio de la cuenta 4,70 / 4,36 -> 5,01 / 4,43)
STATE, TRADES = "mensual_state.json", "mensual_trades.csv"
RISK = 7.5   # dic. 2026 (3.a ronda): de 5 a 7,5 €. Cuenta: ratio 2011-hoy 19,5 -> 20,4, 2019-hoy 24,3 -> 26,0; con x2,5 la caída se dispara
EMA_W, WARM, LOOK_W = 10, 24, 12
num, send = rb.num, rb.send
NAMES = {"S1": "ruptura ATR (tu S1) en mensual", "S5": "tu S5 en mensual", "12m": "máximo/mínimo de 12 meses"}


def weekly(d):
    """Velas mensuales solo de meses ya terminados (la marca es el ultimo dia del mes)."""
    w = d.resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    today = pd.Timestamp.now(tz="UTC").normalize()
    w = w[w.index.normalize() < today]          # el mes en curso aun no ha cerrado
    w["volume"] = 0.0
    return w


LOOSE_RB, LOOSE_MB = (3.0, 6.0), None   # dic. 2026: S1/S5 al ir +3R el stop dinamico pasa de 3 a 6 ATR. None = sin cambio


def run(mkt, d, cost):
    """{estrategia: (operaciones, señal pendiente, ATR del trailing)} en velas mensuales, ya sin ventas en índices/acciones."""
    w = weekly(d)
    e = w.close.ewm(span=EMA_W, adjust=False).mean()
    up, dn = w.close > e, w.close < e
    out = {}
    for name, keys, rr, am, _ in rb.STRATS:
        tr, pend = rb.trail_engine(w, up, dn, pb.signal(w, keys), am, WARM, cost, LONG_ONLY_ALL, loose=LOOSE_RB)
        out[name[:2]] = (tr, pend, rb.TRAIL_ATR, am)
    old = mb.LOOK
    try:
        mb.LOOK = LOOK_W
        tr, pend = mb.engine(w, cost, long_only=LONG_ONLY_ALL, loose=LOOSE_MB)
    finally:
        mb.LOOK = old
    out["12m"] = (tr, pend, mb.TRAIL_ATR, mb.SL_ATR)
    for k, (tr, pend, ta, am) in list(out.items()):
        out[k] = ([t for t in tr if rb.allowed(mkt, t["dir"])],
                  pend if (not pend or rb.allowed(mkt, pend["dir"])) else None, ta, am)
    return w, out


def key(mkt, strat, signal_bar):
    return "M|%s|%s|%s" % (mkt, strat, signal_bar.strftime("%Y-%m-%d"))


def msg_signal(mkt, icon, strat, p, trail, am):
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    stop = p.get("stop_ref", p["ref_price"] - p["dir"] * p.get("stop_dist", 0))
    dist = abs(p["ref_price"] - stop)
    cripto = mkt in rb.CRYPTO
    return sm.with_line("\n".join([
        "📅 Mensual %s · %s %s (simulado)" % (strat, icon, mkt),
        rb.arriesga(RISK),
        "",
        "Señal: %s a mercado en la próxima apertura (%s)" % (lado, "ya, la cripto no cierra" if cripto else "el primer día de mercado del mes"),
        "Estrategia: %s, con la mes ya cerrado." % NAMES[strat],
        "SL inicial ≈ %s (%g ATR mensual; a %s del cierre mensual %s)" % (num(stop), am, num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%g ATR mensual) del mejor cierre mensual%s. Te aviso cada mes si hay que "
        "moverlo." % (num(trail * p["atr"]), trail, " (a 6 ATR cuando vaya +3R)" if trail == rb.TRAIL_ATR and LOOSE_RB else ""),
        rb.size_line(mkt, dist, p["ref_price"], RISK),
        "",
        "Por qué: en mensual tus estrategias pillan las tendencias muy largas (de meses o años). Acierta ~4 de cada 10 y las "
        "buenas suelen ser muy grandes: paciencia. Solo en demo.",
    ]), p["dir"], mkt=mkt)


def trades_for_coordinator(mkt, d, cost):
    """Lista de operaciones mensuales para el coordinador y el resumen (mismo formato que los otros bots)."""
    w, out = run(mkt, d, cost)
    res = []
    for strat, (tr, pend, _ta, _am) in out.items():
        for t in tr:
            res.append(("Mensual " + strat, key(mkt, strat, t["signal_bar"]), t))
        if pend:
            res.append(("Mensual " + strat, key(mkt, strat, pend["signal_bar"]), dict(pend, status="señal")))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📅 Prueba: el bot mensual (S1, S5 y máximo de 12 meses en velas mensuales) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    if not first and "r75" not in st and not a.backtest:
        send("📅 Ajuste (dic. 2026): el bot mensual pasa de 5 € a 7,5 € por operación. Con el resto de bots la cuenta "
             "gana más con la misma caída, también en 2019-hoy.")
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("📅 Bot mensual en marcha (simulado): tus estrategias S1, S5 y máximo/mínimo de 12 meses en velas "
             "mensuales, en 17 mercados, 7,5 € por operación. Solo compras en índices y acciones. Pasa el día 1 de cada "
             "mes con el mes cerrado. Hará muy pocas operaciones (unas 7 al año) y muy largas.")
    rows, moves, allR = [], [], []
    cclosed = rb.coord_closed("mensual")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            w, out = run(mkt, d, cost)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        for strat, (trades, pending, trail, am) in out.items():
            closed = [t for t in trades if t["status"] == "cerrada"]
            if a.backtest:
                allR += [(t["entry_bar"], strat, mkt, t["R"]) for t in closed]
                continue
            if pending and pending["signal_bar"] + pd.Timedelta(days=35) >= start:
                kk = "s|" + key(mkt, strat, pending["signal_bar"])
                if kk not in sent and rb.ssend(msg_signal(mkt, icon, strat, pending, trail, am),
                                             rb.nota_nueva(icon, mkt, "Mensual " + strat, pending["dir"], RISK, "entra en la próxima apertura")):
                    sent.add(kk)
            for t in trades:
                if t["signal_bar"] + pd.Timedelta(days=35) < start:
                    continue
                kb = key(mkt, strat, t["signal_bar"])
                if "s|" + kb not in sent:
                    p_ = dict(dir=t["dir"], stop_ref=t["stop"], ref_price=t["entry"], signal_bar=t["signal_bar"],
                              atr=t["atr"])
                    if rb.ssend(msg_signal(mkt, icon, strat, p_, trail, am), rb.nota_nueva(icon, mkt, "Mensual " + strat, t["dir"], RISK, "ya ha entrado")):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and rb.ssend("📅 %s %s · Mensual %s · ✅ Entrada simulada a %s (apertura "
                                                   "del %s). SL inicial %s · sin TP (stop dinámico mensual)." % (
                                                       icon, mkt, strat, num(t["entry"]),
                                                       (t["entry_bar"] - pd.offsets.MonthBegin(1)).strftime("%m/%Y"),
                                                       num(t["stop"])), None):
                    sent.add("e|" + kb)
                if kb in cclosed:          # el coordinador ya te mandó cerrarla
                    stops.pop(kb, None)
                    continue
                if t["status"] == "abierta":
                    prev = stops.get(kb, t["stop"])
                    if abs(t["cur_stop"] - prev) > 1e-9:
                        moves.append((kb, "%s %s %s %s: SL → %s (antes %s) · va %s R" % (
                            icon, mkt, strat, "compra" if t["dir"] == 1 else "venta", num(t["cur_stop"]), num(prev),
                            ("%+.1f" % t["open_R"]).replace(".", ",")), t["cur_stop"]))
                    stops.setdefault(kb, t["stop"])
                else:
                    stops.pop(kb, None)
                    if "c|" + kb not in sent and rb.ssend("📅 %s %s · Mensual %s · %s Operación cerrada por %s: %s R (%s €)." % (
                            icon, mkt, strat, "🎯" if t["R"] > 0 else "🛑", t["motivo"],
                            ("%+.2f" % t["R"]).replace(".", ","), num(t["R"] * RISK, 2)),
                            rb.nota_cerrada(icon, mkt, "Mensual " + strat, t["dir"], t["R"], RISK, t["motivo"])):
                        sent.add("c|" + kb)
                    rows.append({"mercado": mkt, "estrategia": strat, "lado": "compra" if t["dir"] == 1 else "venta",
                                 "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 4),
                                 "sl_inicial": round(t["stop"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                                 "R": round(t["R"], 3), "riesgo_eur": RISK, "resultado_eur": round(t["R"] * RISK, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "s", "m", "R"])
        for s_, g in b.groupby("s"):
            print("Mensual %-4s %4d operaciones · acierto %2.0f %% · media %+.2f R" % (s_, len(g), 100 * (g.R > 0).mean(), g.R.mean()))
        print("Total: %d operaciones, %+.0f € con 7,5 € por operación" % (len(b), b.R.sum() * RISK))
        return
    if moves:
        if rb.ssend("🔧 Actualiza tus stops (bot mensual, simulado):\n" + "\n".join(m[1] for m in moves), None):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops, "r75": True}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
