"""
Bot SIMULADO de ORDER BLOCKS (Smart Money Concepts) en velas DIARIAS -> Telegram.

Mercados del bot de rupturas (menos IBEX y DAX) (usa sus listas, descargas y mensajes de rupturas_bot.py).
Regla:
  Estructura con pivotes de 2 velas a cada lado (confirmados 2 velas despues).
  BOS alcista = la vela cierra por encima del ultimo maximo de swing (la anterior cerraba por debajo).
  Order Block alcista = la ultima vela bajista entre el ultimo minimo de swing y la vela del BOS.
  Solo a favor de la tendencia SEMANAL (precio semanal sobre su EMA 50 para compras, debajo para ventas).
  ORDEN LIMITADA a MITAD del OB (el "mean threshold" del Smart Money), valida 10 velas.
  Se anula si una vela CIERRA al otro lado del OB antes de ejecutarse, o si hay una rotura de estructura nueva
  (entonces se evalua esa). Una sola orden viva por mercado y una operacion a la vez.
  SL: al otro lado del OB (-/+ 0,1 ATR). Sin TP: stop dinamico a 8 ATR del mejor cierre, maximo 250 velas.
  (dic. 2026, 2.a ronda: antes entrada en el borde del OB y 5 ATR. Busqueda de 3.000 combinaciones elegidas con
  1995-2010 y comprobadas con 2011-hoy: de +0,95 R a +2,26 R por operacion (+2,01 / +2,38), unos 350 €/año sola
  (antes ~185); en la cuenta, ratio de 5,26 / 5,85 a 6,13 / 6,18. Estable entre 7 y 10 ATR.)
  (dic. 2026: antes giros K=3, orden valida 20 velas, 3 ATR / 120 velas. Elegido solo con 1995-2010; en 2011-hoy el
  bot paso de +0,40 a +0,82 R por operacion y de ratio 0,50 a 1,00.)

Resultados (15 mercados, simulacion sin mirar el futuro): ~1.900 operaciones, +0,39 R de media (2020-hoy +0,67 R).
Solo el 21 % de sus operaciones coincide con los bots de rupturas y de soportes. Riesgo: 2,5 € por operacion (0,25 % del saldo; dic. 2026, antes 5 €).

Uso:
  python ob_bot.py              # una pasada
  python ob_bot.py --test       # mensaje de prueba a Telegram
  python ob_bot.py --backtest   # resultado con los datos descargados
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

RISK = 2.5    # dic. 2026: de 5 a 2,5 € (0,25 % del saldo). Junto con Soportes a 3,75 €: misma ganancia y peor caída de
#              la cuenta de -42 % a -32 % (2011-hoy, riesgo en % del saldo).
SKIP = {"IBEX 35", "DAX"}       # en estos dos el Order Block no ha funcionado en el backtest
K, VALID, TRAIL_ATR, MAX_BARS = 2, 10, 8.0, 250
ENTRY_MID = True          # entrada a mitad del Order Block (False = en el borde, como antes)
STATE, TRADES = "ob_state.json", "ob_trades.csv"
num, send, size_line = rb.num, rb.send, rb.size_line


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean().values


def weekly_trend(d):
    wk = d.close.resample("W").last()
    t = np.sign(wk - wk.ewm(span=50, adjust=False).mean()).shift(1)       # semana anterior ya cerrada
    return t.reindex(d.index, method="ffill").fillna(0).values


def setups(d, cost):
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a, wk = atr(d), weekly_trend(d)
    idx, n = d.index, len(d)
    SH, SL, SHi, SLi = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1), np.full(n, -1)
    lh = ll = np.nan
    lhi = lli = -1
    for i in range(n):
        j = i - K
        if j >= K:
            if h[j] == h[j - K:j + K + 1].max():
                lh, lhi = h[j], j
            if l[j] == l[j - K:j + K + 1].min():
                ll, lli = l[j], j
        SH[i], SL[i], SHi[i], SLi[i] = lh, ll, lhi, lli
    out, i = [], 210
    while i < n:
        sg = 0
        if not np.isnan(SH[i - 1]) and c[i] > SH[i - 1] and c[i - 1] <= SH[i - 1]:
            sg = 1
        elif not np.isnan(SL[i - 1]) and c[i] < SL[i - 1] and c[i - 1] >= SL[i - 1]:
            sg = -1
        if not sg:
            i += 1
            continue
        start = SLi[i] if sg == 1 else SHi[i]
        ob = None
        if start >= 0:
            for t in range(i, start - 1, -1):
                if (sg == 1 and c[t] < o[t]) or (sg == -1 and c[t] > o[t]):
                    ob = t
                    break
        if ob is None or not ((sg == 1 and wk[i] > 0) or (sg == -1 and wk[i] < 0)):
            i += 1
            continue
        top, bot = h[ob], l[ob]
        entry = (top + bot) / 2 if ENTRY_MID else (top if sg == 1 else bot)
        stop = (bot if sg == 1 else top) - sg * 0.1 * a[i]
        risk = abs(entry - stop)
        if risk < 0.2 * a[i]:
            i += 1
            continue
        s = dict(key=idx[i].strftime("%Y-%m-%d") + ("L" if sg == 1 else "S"), bos_bar=idx[i], dir=sg, ob_top=top,
                 ob_bot=bot, entry=entry, stop=stop, risk=risk, atr=a[i], status="pendiente", fill_bar=None,
                 exit_bar=None, cur_stop=stop, R=None, motivo=None, open_R=None,
                 until=idx[i] + pd.offsets.BDay(VALID))
        fill = None
        nb = None       # nueva rotura de estructura mientras la orden espera: sustituye a esta
        for k in range(i + 1, min(i + 1 + VALID, n)):
            if (not np.isnan(SH[k - 1]) and c[k] > SH[k - 1] and c[k - 1] <= SH[k - 1]) or \
                    (not np.isnan(SL[k - 1]) and c[k] < SL[k - 1] and c[k - 1] >= SL[k - 1]):
                nb = k
                break
        for t in range(i + 1, nb + 1 if nb is not None else min(i + 1 + VALID, n)):
            if (c[t] < bot) if sg == 1 else (c[t] > top):
                s.update(status="anulada", motivo="una vela cerró al otro lado del Order Block", exit_bar=idx[t])
                break
            if (l[t] <= entry) if sg == 1 else (h[t] >= entry):
                fill = t
                break
        else:
            if i + VALID < n:
                s.update(status="anulada", motivo="caducó sin ejecutarse (%d velas)" % VALID, exit_bar=idx[i + VALID])
        if fill is None and nb is not None and s["status"] == "pendiente":
            s.update(status="anulada", motivo="hay una rotura de estructura nueva (te aviso si da otra orden)",
                     exit_bar=idx[nb])
            out.append(s)
            i = nb
            continue
        if fill is None:
            out.append(s)
            if s["status"] == "pendiente":
                return out        # orden aun viva: no se buscan mas
            i += 1
            continue
        s.update(status="abierta", fill_bar=idx[fill])
        best, stop_t, x, Rr, why = entry, stop, None, None, None
        for t in range(fill, min(fill + MAX_BARS, n)):
            if (l[t] <= stop_t) if sg == 1 else (h[t] >= stop_t):
                px = (min(o[t], stop_t) if sg == 1 else max(o[t], stop_t)) if t > fill else stop_t   # hueco: sale a la apertura
                Rr, x = (px - entry) * sg / risk, t
                why = "stop dinámico" if (stop_t - stop) * sg > 1e-9 else "stop inicial"
                break
            best = max(best, c[t]) if sg == 1 else min(best, c[t])
            new = best - sg * TRAIL_ATR * a[t]
            stop_t = max(stop_t, new) if sg == 1 else min(stop_t, new)
        s.update(cur_stop=stop_t, open_R=(c[-1] - entry) * sg / risk)
        if Rr is None and fill + MAX_BARS <= n:
            x = fill + MAX_BARS - 1
            Rr, why = (c[x] - entry) * sg / risk, "tiempo máximo (%d velas)" % MAX_BARS
        if Rr is not None:
            s.update(status="cerrada", exit_bar=idx[x], R=Rr - 2 * cost * entry / risk, motivo=why)
            out.append(s)
            i = x + 1
            continue
        out.append(s)
        return out
    return out


def msg_order(mkt, icon, s, mult=1.0):
    risk = RISK * mult
    lado = "🟢 COMPRA" if s["dir"] == 1 else "🔴 VENTA"
    return sm.with_line("\n".join([
        "%s Order Block · %s (simulado)" % (icon, mkt),
        rb.cross_line(mult),
        rb.arriesga(risk),
        "",
        "Pon la orden limitada: %s en %s" % (lado, num(s["entry"])),
        "Order Block: %s – %s · SL %s (al otro lado del OB)" % (num(s["ob_bot"]), num(s["ob_top"]), num(s["stop"])),
        "Sin TP: stop dinámico a %s (%g ATR) del mejor cierre; o trailing de MT5 a unos %s puntos." % (
            num(TRAIL_ATR * s["atr"]), TRAIL_ATR, num(TRAIL_ATR * s["atr"], 0)),
        size_line(mkt, s["risk"], s["entry"], risk),
        "Válida hasta el %s. Quítala si una vela cierra %s de %s." % (
            s["until"].strftime("%d/%m"), "por debajo" if s["dir"] == 1 else "por encima",
            num(s["ob_bot"] if s["dir"] == 1 else s["ob_top"])),
        "",
        "Por qué: rotura de estructura (BOS) a favor de la tendencia semanal; se entra a mitad del Order Block. "
        "Acierta ~1 de cada 4, pero las buenas suelen ser grandes. Solo en demo.",
    ]), s["dir"], mkt=mkt)


def _ent(full):
    """Avisos que en modo sencillo no se mandan (órdenes pendientes, anulaciones, stops)."""
    return rb.ssend(full, None)


def _fill(s, mkt, icon, risk, full):
    """Orden ejecutada (dic. 2026: con hora, precio, SL y TP también en modo sencillo)."""
    return rb.send(rb.entrada(icon, mkt, "Order Blocks", s["dir"], s["entry"], s["fill_bar"], s["stop"], None, risk))


def _clo(s, mkt, icon, risk, full):
    return rb.ssend(full, rb.nota_cerrada(icon, mkt, "Order Blocks", s["dir"], s["R"], risk, s.get("motivo")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🧱 Prueba: el bot de Order Blocks (15 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    if not first and "r25" not in st and not a.backtest:
        send("🧱 Ajuste (dic. 2026): el bot de Order Blocks pasa de 5 € a 2,5 € por operación (con el riesgo en % del saldo, "
             "la cuenta gana casi lo mismo y su peor caída baja de -42 % a -32 % en el backtest).")
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("🧱 Bot de Order Blocks en marcha (simulado): retesteos de Order Blocks a favor de la tendencia semanal en "
             "velas diarias, en 15 mercados, con stop dinámico y 2,5 € por operación. Te avisaré de cuándo poner "
             "y quitar cada orden limitada, de su ejecución y de su cierre, y de los stops que haya que mover.")
    rows, moves, allR = [], [], []
    cclosed = rb.coord_closed("ob")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        if mkt in SKIP:
            continue
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            ss = [s for s in setups(d, cost) if rb.allowed(mkt, s["dir"])]   # solo compras en indices y acciones
            xf = rb.ema_cross_recent(d)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        if a.backtest:
            r = np.array([s["R"] for s in ss if s["status"] == "cerrada"])
            hh = len(r) // 2
            print("%-13s %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                mkt, len(r), (r > 0).mean() * 100, r.mean(), r[:hh].mean(), r[hh:].mean()))
            allR += [(s["fill_bar"], s["R"]) for s in ss if s["status"] == "cerrada"]
            continue
        for s in ss:
            if s["bos_bar"] + close_after < start:
                continue
            kb = mkt + "|" + s["key"]
            tm = rb.cross_mult(xf, s["bos_bar"], s["dir"])
            if "o|" + kb not in sent and _ent(msg_order(mkt, icon, s, tm)):
                sent.add("o|" + kb)
            if s["status"] == "anulada":
                if "x|" + kb not in sent and _ent("%s %s · ⛔ Orden de Order Block anulada: %s. Si la tenías puesta, "
                                                   "quítala." % (icon, mkt, s["motivo"])):
                    sent.add("x|" + kb)
                continue
            if s["fill_bar"] is not None and "f|" + kb not in sent and _fill(s, mkt, icon, RISK * tm,
                    "%s %s · 🧱 ✅ Orden ejecutada a %s (%s). SL inicial %s · sin TP (stop dinámico)." % (
                        icon, mkt, num(s["entry"]), s["fill_bar"].strftime("%d/%m"), num(s["stop"]))):
                sent.add("f|" + kb)
            if kb in cclosed:          # el coordinador ya te mandó cerrarla
                stops.pop(kb, None)
                continue
            if s["status"] == "abierta":
                prev = stops.get(kb, s["stop"])
                if abs(s["cur_stop"] - prev) > 1e-9:
                    moves.append((kb, "%s %s %s: SL → %s (antes %s) · va %s R" % (
                        icon, mkt, "compra" if s["dir"] == 1 else "venta", num(s["cur_stop"]), num(prev),
                        ("%+.1f" % s["open_R"]).replace(".", ",")), s["cur_stop"]))
                stops.setdefault(kb, s["stop"])
            elif s["status"] == "cerrada":
                stops.pop(kb, None)
                if "c|" + kb not in sent and _clo(s, mkt, icon, RISK * tm, "%s %s · 🧱 %s Operación cerrada por %s: %s R (%s)." % (
                        icon, mkt, "🎯" if s["R"] > 0 else "🛑", s["motivo"], ("%+.2f" % s["R"]).replace(".", ","),
                        s["exit_bar"].strftime("%d/%m"))):
                    sent.add("c|" + kb)
                rows.append({"mercado": mkt, "lado": "compra" if s["dir"] == 1 else "venta",
                             "bos": s["bos_bar"].date(), "entrada": round(s["entry"], 4), "sl_inicial": round(s["stop"], 4),
                             "ejecutada": s["fill_bar"].date(), "cierre": s["exit_bar"].date(), "motivo": s["motivo"],
                             "R": round(s["R"], 3), "riesgo_eur": RISK * tm, "resultado_eur": round(s["R"] * RISK * tm, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, media %+.2f R, total %+.0f € con %g € por operacion" % (
                lab, len(x), x.R.mean(), x.R.sum() * RISK, RISK))
        return
    if moves:
        if _ent("🔧 Actualiza tus stops (Order Blocks, simulado):\n" + "\n".join(m[1] for m in moves)):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops, "r25": True}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
