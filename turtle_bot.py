"""
Bot SIMULADO TURTLE S2 con PIRAMIDACION (sistema original con ORDENES STOP) en velas DIARIAS -> Telegram.

Mercados: los 17 del bot de rupturas.  N = media de 20 dias del rango verdadero.
  ENTRADA: orden stop en el maximo de las 55 velas anteriores (compra) y en el minimo (venta). Si el precio la toca
           durante el dia, entras (1 unidad).
  ANADIR:  orden stop 0,5 N mas alla de la ultima entrada -> otra unidad (maximo 4).
  STOP:    2 N detras de la ULTIMA unidad, para todas las unidades.
  SALIDA:  orden stop en el minimo de 20 velas (compras) / maximo de 20 velas (ventas).
Riesgo: 1,25 € por unidad (5 € como mucho con 4 unidades).
SOLO COMPRAS (dic. 2026) en todos los mercados de este bot (antes vendia en metales y cripto): en el backtest
1995-hoy, misma ganancia (~200 €/año) con menos caida (-155 € -> -138 €) y la cuenta de 5,41 / 5,41 a 5,48 / 5,80.
(La Tortuga del bot Cripto 4h usa este mismo motor pero sigue comprando y vendiendo.)
Backtest 17 mercados (con costes): media +2,3 R por operacion (sobre 1 unidad), positivo en las dos mitades; con tu
cartera y el coordinador la ganancia por euro de caida pasa de 1,54 a 1,60 (2020-hoy: de 2,85 a 2,99).

Cada noche manda UN mensaje con las ordenes para manana (solo mercados cerca de romper y los que tienes dentro),
y avisos cuando se ejecuta una entrada, una unidad nueva o una salida.

Uso:
  python turtle_bot.py              # una pasada
  python turtle_bot.py --test       # mensaje de prueba
  python turtle_bot.py --backtest   # resultado con los datos descargados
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

RISK_UNIT, MAX_UNITS, ADD_N, STOP_N, IN_LB, OUT_LB, NEAR_N = 1.25, 4, 0.5, 2.0, 55, 20, 2.0
OUT_LB_D = 30   # dic. 2026: la Tortuga DIARIA (solo compras) sale por el mínimo de 30 días en vez de 20. Re-ejecutando los
# bots reales 1993-hoy: ratio de la cuenta 6,74 / 13,50 -> 6,82 / 13,82 (25 y 40 días también mejoran el periodo reciente).
# El Cripto 4h (llama a engine sin long_only) sigue con OUT_LB = 20, que es con lo que está probado.
STOP_N_C4 = 1.5   # dic. 2026: la Tortuga de CRIPTO 4h (engine sin long_only) pone el stop a 1,5 N en vez de 2 N. BTC 2017-hoy:
#   +660 -> +945 R (mejor antes y después de 2022); últimos 2 años también mejor en ETH (+149 -> +231 R) y SOL (+88 -> +117 R).
#   Con 1,25 y 1,75 también mejora. Mismo riesgo en € por unidad (la posición es algo mayor). La Tortuga diaria sigue en 2 N.
LONG_ONLY_ALL = True      # la Tortuga diaria solo compra (el bot Cripto 4h llama a engine() sin esto)
STATE, TRADES = "turtle_state.json", "turtle_trades.csv"
num, send = rb.num, rb.send


def engine(d, cost, long_only=False):
    """Devuelve (operaciones, plan_para_manana). long_only=True: ignora las roturas a la baja."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    n = len(c)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    N = pd.Series(tr).rolling(20).mean().values
    H55 = pd.Series(h).rolling(IN_LB).max().shift(1).values
    L55 = pd.Series(l).rolling(IN_LB).min().shift(1).values
    olb = OUT_LB_D if long_only else OUT_LB
    sn = STOP_N if long_only else STOP_N_C4
    H20 = pd.Series(h).rolling(olb).max().shift(1).values
    L20 = pd.Series(l).rolling(olb).min().shift(1).values
    idx, out, i = d.index, [], 260
    while i < n:
        sg = 1 if h[i] > H55[i] else (-1 if l[i] < L55[i] and not long_only else 0)
        if not sg or np.isnan(N[i]):
            i += 1
            continue
        Nn = N[i]
        en = max(H55[i], o[i]) if sg == 1 else min(L55[i], o[i])
        units = [(idx[i], en)]
        stop = en - sg * sn * Nn
        t_ = dict(start=idx[i], dir=sg, N=Nn, units=units, stop=stop, status="abierta", exit_bar=None,
                  exit_price=None, R=None, motivo=None)
        x = None
        for t in range(i, n):
            if t > i and ((l[t] <= stop) if sg == 1 else (h[t] >= stop)):
                px, x, why = (min(stop, o[t]) if sg == 1 else max(stop, o[t])), t, "stop (2 N)"
                break
            if t > i and ((l[t] < L20[t]) if sg == 1 else (h[t] > H20[t])):
                lv = L20[t] if sg == 1 else H20[t]
                px, x, why = (min(lv, o[t]) if sg == 1 else max(lv, o[t])), t, "rotura contraria de 20 días"
                break
            while len(units) < MAX_UNITS and ((h[t] >= units[-1][1] + ADD_N * Nn) if sg == 1 else
                                              (l[t] <= units[-1][1] - ADD_N * Nn)):
                units.append((idx[t], units[-1][1] + sg * ADD_N * Nn))
                stop = units[-1][1] - sg * sn * Nn
        risk = sn * Nn
        if x is None:
            t_.update(units=units, stop=stop, open_R=sum((c[-1] - u) * sg for _, u in units) / risk)
            out.append(t_)
            exit_lv = (l[n - olb:].min() if sg == 1 else h[n - olb:].max())
            plan = dict(inpos=True, dir=sg, N=Nn, units=len(units), stop=stop, exit=exit_lv,
                        add=(units[-1][1] + sg * ADD_N * Nn) if len(units) < MAX_UNITS else None,
                        protect=max(stop, exit_lv) if sg == 1 else min(stop, exit_lv), close=c[-1])
            return out, plan
        R = sum((px - u) * sg for _, u in units) / risk - len(units) * 2 * cost * en / risk
        t_.update(units=units, stop=stop, status="cerrada", exit_bar=idx[x], exit_price=px, R=R, motivo=why)
        out.append(t_)
        i = x + 1
    Nl = N[-1]
    plan = dict(inpos=False, N=Nl, buy=h[n - IN_LB:].max(), sell=l[n - IN_LB:].min(), close=c[-1])
    return out, plan


def units_line(mkt, N, price):
    return rb.size_line(mkt, STOP_N * N, price, RISK_UNIT).replace("arriesgar 1,2 €", "arriesgar 1,25 €")


def _usend(j, t, mkt, icon, full, ud=None, up=None, sl=None):
    """Cada unidad que entra, con su hora, precio, SL (el de todas) y TP (dic. 2026: también en modo sencillo)."""
    if ud is None:
        return rb.ssend(full, None)
    return rb.send(rb.entrada(icon, mkt, "Tortuga (unidad %d de %d)" % (j + 1, MAX_UNITS), t["dir"], up, ud, sl,
                              "sin objetivo fijo (sale al romper el canal contrario o al tocar el SL)", RISK_UNIT,
                              extra="🐢 Puede añadir hasta %d unidades si sigue a favor; el SL vale para todas" % MAX_UNITS))


def _csend(t, mkt, icon, full):
    return rb.ssend(full, rb.nota_cerrada(icon, mkt, "Tortuga (%d unidades)" % len(t["units"]), t["dir"], t["R"],
                                          RISK_UNIT, t["motivo"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🐢 Prueba: el bot Turtle (17 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first and not a.backtest:
        send("🐢 Bot Turtle en marcha (simulado): roturas de 55 días con órdenes STOP, hasta 4 unidades, stop a 2 N y "
             "salida en la rotura contraria de 20 días, en 17 mercados. 1,25 € por unidad. Cada noche te mando las "
             "órdenes para mañana en un solo mensaje.")
    rows, allR, lines_near, lines_in, lines_old = [], [], [], [], []
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            trades, plan = engine(d, cost, LONG_ONLY_ALL)
            trades = [t for t in trades if rb.allowed(mkt, t["dir"])]   # solo compras en indices y acciones
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        if a.backtest:
            r = np.array([t["R"] for t in trades if t["status"] == "cerrada"])
            hh = len(r) // 2
            print("%-13s %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                mkt, len(r), (r > 0).mean() * 100, r.mean(), r[:hh].mean(), r[hh:].mean()))
            allR += [(t["start"], t["R"]) for t in trades if t["status"] == "cerrada"]
            continue
        # avisos de lo que ya ha pasado (entradas, unidades, salidas)
        for t in trades:
            if t["start"] + close_after < start:
                continue
            kb = "%s|%s" % (mkt, t["start"].strftime("%Y-%m-%d"))
            for j, (ud, up) in enumerate(t["units"]):
                ku = "u%d|%s" % (j + 1, kb)
                if ku not in sent and _usend(j, t, mkt, icon, "%s %s · 🐢 ✅ Unidad %d/%d %s ejecutada a %s (%s). Stop de TODAS → %s." % (
                        icon, mkt, j + 1, MAX_UNITS, "compra" if t["dir"] == 1 else "venta", num(up),
                        ud.strftime("%d/%m"), num(up - t["dir"] * STOP_N * t["N"])), ud, up, up - t["dir"] * STOP_N * t["N"]):
                    sent.add(ku)
            if t["status"] == "cerrada":
                kc = "c|" + kb
                if kc not in sent and _csend(t, mkt, icon, "%s %s · 🐢 %s Turtle cerrado por %s (%d unidades): %s R ≈ %s € (%s)." % (
                        icon, mkt, "🎯" if t["R"] > 0 else "🛑", t["motivo"], len(t["units"]),
                        ("%+.2f" % t["R"]).replace(".", ","), num(t["R"] * RISK_UNIT, 1), t["exit_bar"].strftime("%d/%m"))):
                    sent.add(kc)
                rows.append({"mercado": mkt, "lado": "compra" if t["dir"] == 1 else "venta", "inicio": t["start"].date(),
                             "unidades": len(t["units"]), "entrada_1": round(t["units"][0][1], 4),
                             "salida": round(t["exit_price"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                             "R": round(t["R"], 3), "resultado_eur": round(t["R"] * RISK_UNIT, 2)})
        # qué hacer mañana
        vi = (" " + sm.vol_icon(mkt)) if sm.vol_icon(mkt) else ""
        if plan["inpos"]:
            if not rb.allowed(mkt, plan["dir"]):
                continue                    # venta en índice/acción: no se opera
            op = [t for t in trades if t["status"] == "abierta"]
            if op and op[-1]["start"] + close_after < start:
                lines_old.append("%s %s (%s)" % (icon, mkt, "compra" if plan["dir"] == 1 else "venta"))
                continue
            side = "COMPRA" if plan["dir"] == 1 else "VENTA"
            txt = "• %s %s%s · %s con %d de %d unidades · stop de TODAS en %s" % (
                icon, mkt, vi, side, plan["units"], MAX_UNITS, num(plan["protect"]))
            if plan["add"] is not None:
                txt += " · añade otra unidad si %s a %s (orden %s stop; %s)" % (
                    "sube" if plan["dir"] == 1 else "baja", num(plan["add"]), "buy" if plan["dir"] == 1 else "sell",
                    units_line(mkt, plan["N"], plan["add"]).lower())
            lines_in.append(txt)
        else:
            N_ = plan["N"]
            near_b = plan["buy"] - plan["close"] <= NEAR_N * N_
            near_s = plan["close"] - plan["sell"] <= NEAR_N * N_ and rb.allowed(mkt, -1) and not LONG_ONLY_ALL
            if near_b:
                lines_near.append("• %s %s%s · 🟢 COMPRA si sube a %s (orden buy stop) · stop %s · %s" % (
                    icon, mkt, vi, num(plan["buy"]), num(plan["buy"] - STOP_N * N_), units_line(mkt, N_, plan["buy"]).lower()))
            if near_s:
                lines_near.append("• %s %s%s · 🔴 VENTA si baja a %s (orden sell stop) · stop %s · %s" % (
                    icon, mkt, vi, num(plan["sell"]), num(plan["sell"] + STOP_N * N_), units_line(mkt, N_, plan["sell"]).lower()))
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, media %+.2f R, total %+.0f € con %g € por unidad" % (
                lab, len(x), x.R.mean(), x.R.sum() * RISK_UNIT, RISK_UNIT))
        return
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    kd = "plan|" + today
    if kd not in sent:
        msg = ["🐢 TURTLE · qué hacer hoy (simulado)", "",
               "1️⃣ ÓRDENES NUEVAS: ponlas en MT5 como órdenes pendientes. Solo entran si el precio llega a ese "
               "nivel. Las que pusiste otros días y ya no salgan aquí, bórralas."] + (lines_near or ["• ninguna hoy"])
        msg += ["", "2️⃣ TUS POSICIONES TURTLE (las que han entrado desde que activaste el bot): pon el stop donde dice."] + (
            lines_in or ["• ninguna"])
        if lines_old:
            msg += ["", "3️⃣ NO HAGAS NADA con estas: el sistema ya estaba dentro antes de que activaras el bot y "
                    "llegarías tarde: " + ", ".join(lines_old) + "."]
        try:
            pb_, _d, _b, _v = sm.score(1)
            ps_, _d, _b, _v = sm.score(-1)
            fav = "las compras" if pb_ > ps_ else ("las ventas" if ps_ > pb_ else "ni compras ni ventas")
            msg += ["", "ℹ️ Solo información (no cambia lo que tienes que hacer): 🚦 semáforo compras %d/4 · ventas %d/4 → "
                    "hoy el mercado favorece %s. 🔥 junto a un mercado = está muy movido (históricamente peor); "
                    "🧊 = tranquilo (mejor)." % (pb_, ps_, fav)]
        except Exception:  # noqa: BLE001
            pass
        msg += ["Cada unidad arriesga 1,25 €."]
        if rb.ssend("\n".join(msg), None):
            sent.add(kd)
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
