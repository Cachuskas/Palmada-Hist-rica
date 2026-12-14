"""
Bot SIMULADO de MAXIMO/MINIMO DE 52 SEMANAS en velas DIARIAS -> Telegram.

Mismos mercados que el bot de rupturas menos el Russell (usa listas, descargas y mensajes de rupturas_bot.py).
Regla:
  COMPRA: la vela cierra por encima del cierre mas alto de las 250 velas anteriores (~52 semanas).
  VENTA:  la vela cierra por debajo del cierre mas bajo de las 250 velas anteriores.
  Entrada en la apertura siguiente. SL inicial: 1,5 ATR. SOLO COMPRAS (dic. 2026, 2.a ronda).
  Sin TP: stop dinamico a 6 ATR del mejor cierre (solo se mueve a favor), maximo 250 velas.
  (dic. 2026, 2.a ronda: antes 2 ATR / 5 ATR / compras y ventas. Backtest 1995-hoy: de +1,12 R a +2,03 R por
  operacion (+1,89 / +2,12), sola de 88/155 a 142/250 €/año; en la cuenta, ratio de 4,90 / 5,14 a 5,53 / 6,35.
  Estable con stop 1,25-1,75 ATR. Los bots semanal, mensual y cripto 4h usan este motor con sus propios ajustes.)
  (dic. 2026: antes 3 ATR / 120 velas. Elegido solo con 1995-2010; en 2011-hoy el ratio ganancia/caida del bot
  paso de 0,95 a 1,62 y la cartera de 1,45 a 1,53. Menos operaciones y mas largas; acierta algo menos.)

Backtest (15 mercados): ~20 operaciones/ano, acierto ~40 %, media +0,47 R, positiva en ambas mitades del
historico en los 13. Solo un tercio de sus operaciones coincide con el bot de rupturas; juntos ganan mas
por cada R de caida (0,90 -> 1,00).
Riesgo: 5 EUR por operacion.

Uso:
  python max52_bot.py              # una pasada
  python max52_bot.py --test       # mensaje de prueba a Telegram
  python max52_bot.py --backtest   # resultado con los datos descargados
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb
import semaforo as sm  # semáforo 0-4 (solo informativo)

RISK = 5.0
LOOK, SL_ATR, TRAIL_ATR, MAX_BARS = 250, 2.0, 5.0, 250   # los usan el semanal, el mensual y el cripto 4h
D_SL_ATR, D_TRAIL_ATR, D_LONG_ONLY = 1.5, 6.0, True        # version DIARIA (este bot)
D_LOOSE = (5.0, 12.0)   # dic. 2026: en el diario, al ir +5R el stop dinamico pasa de 6 a 12 ATR
SKIP = {"RUSSELL 2000", "DAX"}      # en estos dos no ha funcionado en el backtest
STATE, TRADES = "max52_state.json", "max52_trades.csv"
num, send, size_line = rb.num, rb.send, rb.size_line


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean().values


def engine(d, cost, daily=False, long_only=None, loose=None):
    """Devuelve (operaciones, senal_pendiente). daily=True: ajustes de la version diaria (D_*)."""
    SL_ATR_, TRAIL_ATR_ = (D_SL_ATR, D_TRAIL_ATR) if daily else (SL_ATR, TRAIL_ATR)
    long_only = (daily and D_LONG_ONLY) if long_only is None else long_only
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a = atr(d)
    hh = d.close.rolling(LOOK).max().shift(1).values
    ll = d.close.rolling(LOOK).min().shift(1).values
    idx, n, out, i = d.index, len(d), [], LOOK + 1
    while i < n:
        sg = 1 if c[i] > hh[i] else (-1 if c[i] < ll[i] and not long_only else 0)
        lvl = hh[i] if sg == 1 else ll[i]
        if not sg or np.isnan(a[i]):
            i += 1
            continue
        if i == n - 1:      # senal en la ultima vela cerrada: entrada en la proxima apertura
            return out, dict(dir=sg, level=lvl, stop_ref=c[i] - sg * SL_ATR_ * a[i], ref_price=c[i],
                             signal_bar=idx[i], atr=a[i])
        e = i + 1
        entry = o[e]
        stop = entry - sg * SL_ATR_ * a[i]
        risk, init = abs(entry - stop), stop
        best, x, Rr, why = entry, None, None, None
        for t in range(e, min(e + MAX_BARS, n)):
            if (l[t] <= stop) if sg == 1 else (h[t] >= stop):
                px = ((min(o[t], stop) if sg == 1 else max(o[t], stop)) if t > e else stop) if daily else stop
                Rr, x = (px - entry) * sg / risk, t
                why = "stop dinámico" if (stop - init) * sg > 1e-9 else "stop inicial"
                break
            best = max(best, c[t]) if sg == 1 else min(best, c[t])
            L_ = loose if loose is not None else (D_LOOSE if daily else None)
            tr_ = L_[1] if (L_ and (best - entry) * sg >= L_[0] * risk) else TRAIL_ATR_
            new = best - sg * tr_ * a[t]
            stop = max(stop, new) if sg == 1 else min(stop, new)
        t_ = dict(signal_bar=idx[i], entry_bar=idx[e], dir=sg, level=lvl, entry=entry, stop=init, cur_stop=stop,
                  risk=risk, atr=a[i], status="abierta", exit_bar=None, R=None, motivo=None,
                  open_R=(c[-1] - entry) * sg / risk)
        if Rr is None and e + MAX_BARS <= n:
            x = e + MAX_BARS - 1
            Rr, why = (c[x] - entry) * sg / risk, "tiempo máximo (%d velas)" % MAX_BARS
        if Rr is not None:
            t_.update(status="cerrada", exit_bar=idx[x], R=Rr - 2 * cost * entry / risk, motivo=why)
            out.append(t_)
            i = x + 1
            continue
        out.append(t_)
        return out, None
    return out, None


def msg_signal(mkt, icon, p, mult=1.0):
    risk = RISK * mult
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    dist = abs(p["ref_price"] - p["stop_ref"])
    return sm.with_line("\n".join([
        "%s Máximo de 52 semanas · %s (simulado)" % (icon, mkt),
        rb.cross_line(mult),
        "👉 Arriesga %s €" % num(risk, 1),
        "",
        "Señal: %s a mercado en la próxima apertura" % lado,
        "Ha cerrado %s del %s de 52 semanas (%s)." % ("por encima" if p["dir"] == 1 else "por debajo",
                                                    "máximo" if p["dir"] == 1 else "mínimo", num(p["level"])),
        "SL inicial ≈ %s (%g ATR; a %s del cierre %s)" % (
            num(p["stop_ref"]), D_SL_ATR, num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%g ATR) del mejor cierre (a 12 ATR cuando vaya +5R); o trailing de MT5 a unos %s puntos." % (
            num(D_TRAIL_ATR * p["atr"]), D_TRAIL_ATR, num(D_TRAIL_ATR * p["atr"], 0)),
        size_line(mkt, dist, p["ref_price"], risk),
        "",
        "Por qué: el precio marca su extremo de todo el año; las tendencias así suelen seguir. Acierta ~4 de "
        "cada 10, pero las buenas suelen ser grandes. Solo en demo.",
    ]), p["dir"], mkt=mkt)


def _ent(full):
    """Avisos que en modo sencillo no se mandan (entradas, órdenes, stops)."""
    return rb.ssend(full, None)


def _clo(t, mkt, icon, risk, full):
    return rb.ssend(full, rb.nota_cerrada(icon, mkt, "52 semanas", t["dir"], t["R"], risk, t.get("motivo")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🏔️ Prueba: el bot de máximos de 52 semanas (15 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("🏔️ Bot de máximos de 52 semanas en marcha (simulado): compra al romper el máximo del año y vende al "
             "romper el mínimo, en velas diarias en 15 mercados, con stop dinámico y 5 € por operación. Te avisaré de cada señal, entrada y cierre, y en un "
             "solo mensaje diario de los stops que haya que mover.")
    rows, moves, allR = [], [], []
    cclosed = rb.coord_closed("max52")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        if mkt in SKIP:
            continue
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            trades, pending = engine(d, cost, daily=True)
            trades = [t for t in trades if rb.allowed(mkt, t["dir"])]   # solo compras en indices y acciones
            pending = pending if (not pending or rb.allowed(mkt, pending["dir"])) else None
            xf = rb.ema_cross_recent(d)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        if a.backtest:
            r = np.array([t["R"] for t in trades if t["status"] == "cerrada"])
            hh = len(r) // 2
            print("%-13s %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                mkt, len(r), (r > 0).mean() * 100, r.mean(), r[:hh].mean(), r[hh:].mean()))
            allR += [(t["entry_bar"], t["R"]) for t in trades if t["status"] == "cerrada"]
            continue
        base = mkt + "|"
        if pending and pending["signal_bar"] + close_after >= start:
            key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
            if key not in sent and rb.ssend(msg_signal(mkt, icon, pending, rb.cross_mult(xf, pending["signal_bar"], pending["dir"])),
                                                rb.nota_nueva(icon, mkt, "52 semanas", pending["dir"], RISK * rb.cross_mult(xf, pending["signal_bar"], pending["dir"]))):
                sent.add(key)
        for t in trades:
            if t["signal_bar"] + close_after < start:
                continue
            kb = base + t["signal_bar"].strftime("%Y-%m-%d")
            tm = rb.cross_mult(xf, t["signal_bar"], t["dir"])
            if "s|" + kb not in sent:
                p_ = dict(dir=t["dir"], level=t["level"], stop_ref=t["stop"], ref_price=t["entry"],
                          signal_bar=t["signal_bar"], atr=t["atr"])
                if rb.ssend(msg_signal(mkt, icon, p_, tm), rb.nota_nueva(icon, mkt, "52 semanas", t["dir"], RISK * tm, "ya ha entrado")):
                    sent.add("s|" + kb)
            if "e|" + kb not in sent and _ent("%s %s · ✅ Entrada simulada a %s (apertura del %s). SL inicial %s · "
                                               "sin TP (stop dinámico)." % (icon, mkt, num(t["entry"]),
                                                                              t["entry_bar"].strftime("%d/%m"), num(t["stop"]))):
                sent.add("e|" + kb)
            if kb in cclosed:          # el coordinador ya te mandó cerrarla
                stops.pop(kb, None)
                continue
            if t["status"] == "abierta":
                prev = stops.get(kb, t["stop"])
                if abs(t["cur_stop"] - prev) > 1e-9:
                    moves.append((kb, "%s %s %s: SL → %s (antes %s) · va %s R" % (
                        icon, mkt, "compra" if t["dir"] == 1 else "venta", num(t["cur_stop"]), num(prev),
                        ("%+.1f" % t["open_R"]).replace(".", ",")), t["cur_stop"]))
                stops.setdefault(kb, t["stop"])
            else:
                stops.pop(kb, None)
                if "c|" + kb not in sent and _clo(t, mkt, icon, RISK * tm, "%s %s · 🏔️ %s Operación cerrada por %s: %s R (%s)." % (
                        icon, mkt, "🎯" if t["R"] > 0 else "🛑", t["motivo"], ("%+.2f" % t["R"]).replace(".", ","),
                        t["exit_bar"].strftime("%d/%m"))):
                    sent.add("c|" + kb)
                rows.append({"mercado": mkt, "lado": "compra" if t["dir"] == 1 else "venta",
                             "senal": t["signal_bar"].date(), "extremo_52s": round(t["level"], 4),
                             "entrada": round(t["entry"], 4), "sl_inicial": round(t["stop"], 4),
                             "cierre": t["exit_bar"].date(), "motivo": t["motivo"], "R": round(t["R"], 3),
                             "riesgo_eur": RISK * tm, "resultado_eur": round(t["R"] * RISK * tm, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, media %+.2f R, total %+.0f € con 5 € por operacion" % (
                lab, len(x), x.R.mean(), x.R.sum() * RISK))
        return
    if moves:
        if _ent("🔧 Actualiza tus stops (52 semanas, simulado):\n" + "\n".join(m[1] for m in moves)):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
