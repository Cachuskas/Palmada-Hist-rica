"""
BOT SEMANAL (simulado) -> Telegram. Tus estrategias S1, S5 y 52 semanas, pero en VELAS SEMANALES.

Pasa el sabado por la manana (y el domingo de reserva, sin repetir avisos), con la semana ya cerrada:
  - Semanal S1: ruptura ATR (como tu S1 diario) en velas semanales, a favor de la tendencia (EMA 40 semanas).
  - Semanal S5: tu S5 diario en velas semanales, a favor de la tendencia (EMA 40 semanas).
  - Semanal 52s: cierre semanal por encima del maximo (o por debajo del minimo) de las ultimas 52 semanas.
Entrada en la proxima apertura (lunes; la cripto ya esta abierta). Sin TP: stop dinamico semanal
(3 ATR semanales en S1/S5, 5 ATR en 52s). SOLO COMPRAS en todos los mercados (dic. 2026: antes tambien vendia en
metales y cripto; sin ventas la cuenta mejora en 1995-2010 y en 2011-hoy, ratio de 4,90 / 4,69 a 5,26 / 5,00).
5 € de riesgo por operacion.

Backtest 1995-hoy (17 mercados, con costes): Semanal 52s +2,47 R por operacion (+2,68 en 1995-2010, +2,34 en
2011-hoy), Semanal S1 +1,60 R, Semanal S5 +0,85 R. Unas 24 operaciones al ano, de ~6 meses, aciertan ~4 de cada 10.
Con el resto de bots y el coordinador: de 1.451 a 1.667 €/ano y ratio ganancia/caida de 1,83 a 1,97.

Uso:
  python semanal_bot.py              # una pasada
  python semanal_bot.py --test       # mensaje de prueba
  python semanal_bot.py --backtest   # resultados historicos (sin mandar nada)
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

STATE, TRADES = "semanal_state.json", "semanal_trades.csv"
RISK = 5.0
EMA_W, WARM, LOOK_W = 40, 60, 52
LONG_ONLY_ALL = True
num, send = rb.num, rb.send
NAMES = {"S1": "ruptura ATR (tu S1) en semanal", "S5": "tu S5 en semanal", "52s": "máximo/mínimo de 52 semanas"}


def weekly(d):
    """Velas semanales (lunes-viernes, cierre el viernes) solo de semanas ya terminadas."""
    w = d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    today = pd.Timestamp.now(tz="UTC").normalize()
    w = w[w.index.normalize() < today]          # la semana del viernes de hoy aun no ha cerrado
    w["volume"] = 0.0
    return w


LOOSE_RB, LOOSE_MB = None, None   # (R, ATR): al ir +R el stop dinamico pasa a ATR. None = sin cambio


def run(mkt, d, cost):
    """{estrategia: (operaciones, señal pendiente, ATR del trailing)} en velas semanales, ya sin ventas en índices/acciones."""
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
    out["52s"] = (tr, pend, mb.TRAIL_ATR, mb.SL_ATR)
    for k, (tr, pend, ta, am) in list(out.items()):
        out[k] = ([t for t in tr if rb.allowed(mkt, t["dir"])],
                  pend if (not pend or rb.allowed(mkt, pend["dir"])) else None, ta, am)
    return w, out


def key(mkt, strat, signal_bar):
    return "W|%s|%s|%s" % (mkt, strat, signal_bar.strftime("%Y-%m-%d"))


def msg_signal(mkt, icon, strat, p, trail, am):
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    stop = p.get("stop_ref", p["ref_price"] - p["dir"] * p.get("stop_dist", 0))
    dist = abs(p["ref_price"] - stop)
    cripto = mkt in rb.CRYPTO
    return sm.with_line("\n".join([
        "🗓️ Semanal %s · %s %s (simulado)" % (strat, icon, mkt),
        "👉 Arriesga %s €" % num(RISK, 1),
        "",
        "Señal: %s a mercado en la próxima apertura (%s)" % (lado, "ya, la cripto no cierra" if cripto else "el lunes"),
        "Estrategia: %s, con la semana ya cerrada." % NAMES[strat],
        "SL inicial ≈ %s (%g ATR semanal; a %s del cierre semanal %s)" % (num(stop), am, num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%g ATR semanal) del mejor cierre semanal. Te aviso cada sábado si hay que "
        "moverlo." % (num(trail * p["atr"]), trail),
        rb.size_line(mkt, dist, p["ref_price"], RISK),
        "",
        "Por qué: en semanal tus estrategias pillan las tendencias largas (de meses). Acierta ~4 de cada 10 y las "
        "buenas suelen ser muy grandes: paciencia. Solo en demo.",
    ]), p["dir"], mkt=mkt)


def trades_for_coordinator(mkt, d, cost):
    """Lista de operaciones semanales para el coordinador y el resumen (mismo formato que los otros bots)."""
    w, out = run(mkt, d, cost)
    res = []
    for strat, (tr, pend, _ta, _am) in out.items():
        for t in tr:
            res.append(("Semanal " + strat, key(mkt, strat, t["signal_bar"]), t))
        if pend:
            res.append(("Semanal " + strat, key(mkt, strat, pend["signal_bar"]), dict(pend, status="señal")))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🗓️ Prueba: el bot semanal (S1, S5 y 52 semanas en velas semanales) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("🗓️ Bot semanal en marcha (simulado): tus estrategias S1, S5 y 52 semanas en velas semanales, en "
             "17 mercados, 5 € por operación y stop dinámico. Solo compras en índices y acciones. Pasa el sábado por "
             "la mañana con la semana cerrada: te aviso de cada señal (para entrar el lunes), entrada y cierre, y de "
             "los stops que haya que mover.")
    rows, moves, allR = [], [], []
    cclosed = rb.coord_closed("semanal")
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
            if pending and pending["signal_bar"] + pd.Timedelta(days=8) >= start:
                kk = "s|" + key(mkt, strat, pending["signal_bar"])
                if kk not in sent and rb.ssend(msg_signal(mkt, icon, strat, pending, trail, am),
                                             rb.nota_nueva(icon, mkt, "Semanal " + strat, pending["dir"], RISK, "entra el lunes en la apertura")):
                    sent.add(kk)
            for t in trades:
                if t["signal_bar"] + pd.Timedelta(days=8) < start:
                    continue
                kb = key(mkt, strat, t["signal_bar"])
                if "s|" + kb not in sent:
                    p_ = dict(dir=t["dir"], stop_ref=t["stop"], ref_price=t["entry"], signal_bar=t["signal_bar"],
                              atr=t["atr"])
                    if rb.ssend(msg_signal(mkt, icon, strat, p_, trail, am), rb.nota_nueva(icon, mkt, "Semanal " + strat, t["dir"], RISK, "ya ha entrado")):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and rb.ssend("🗓️ %s %s · Semanal %s · ✅ Entrada simulada a %s (apertura de la semana "
                                                   "del lunes %s). SL inicial %s · sin TP (stop dinámico semanal)." % (
                                                       icon, mkt, strat, num(t["entry"]),
                                                       (t["entry_bar"] - pd.Timedelta(days=4)).strftime("%d/%m"),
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
                    if "c|" + kb not in sent and rb.ssend("🗓️ %s %s · Semanal %s · %s Operación cerrada por %s: %s R (%s €)." % (
                            icon, mkt, strat, "🎯" if t["R"] > 0 else "🛑", t["motivo"],
                            ("%+.2f" % t["R"]).replace(".", ","), num(t["R"] * RISK, 2)),
                            rb.nota_cerrada(icon, mkt, "Semanal " + strat, t["dir"], t["R"], RISK, t["motivo"])):
                        sent.add("c|" + kb)
                    rows.append({"mercado": mkt, "estrategia": strat, "lado": "compra" if t["dir"] == 1 else "venta",
                                 "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 4),
                                 "sl_inicial": round(t["stop"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                                 "R": round(t["R"], 3), "riesgo_eur": RISK, "resultado_eur": round(t["R"] * RISK, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "s", "m", "R"])
        for s_, g in b.groupby("s"):
            print("Semanal %-4s %4d operaciones · acierto %2.0f %% · media %+.2f R" % (s_, len(g), 100 * (g.R > 0).mean(), g.R.mean()))
        print("Total: %d operaciones, %+.0f € con 5 € por operación" % (len(b), b.R.sum() * RISK))
        return
    if moves:
        if rb.ssend("🔧 Actualiza tus stops (bot semanal, simulado):\n" + "\n".join(m[1] for m in moves), None):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
