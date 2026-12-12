"""
Bot SIMULADO TURTLE S2 con PIRAMIDACION (sistema original con ORDENES STOP) en velas DIARIAS -> Telegram.

Mercados: los 17 del bot de rupturas.  N = media de 20 dias del rango verdadero.
  ENTRADA: orden stop en el maximo de las 55 velas anteriores (compra) y en el minimo (venta). Si el precio la toca
           durante el dia, entras (1 unidad).
  ANADIR:  orden stop 0,5 N mas alla de la ultima entrada -> otra unidad (maximo 4).
  STOP:    2 N detras de la ULTIMA unidad, para todas las unidades.
  SALIDA:  orden stop en el minimo de 20 velas (compras) / maximo de 20 velas (ventas).
Riesgo: 1,25 € por unidad (5 € como mucho con 4 unidades).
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
STATE, TRADES = "turtle_state.json", "turtle_trades.csv"
num, send = rb.num, rb.send


def engine(d, cost):
    """Devuelve (operaciones, plan_para_manana)."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    n = len(c)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    N = pd.Series(tr).rolling(20).mean().values
    H55 = pd.Series(h).rolling(IN_LB).max().shift(1).values
    L55 = pd.Series(l).rolling(IN_LB).min().shift(1).values
    H20 = pd.Series(h).rolling(OUT_LB).max().shift(1).values
    L20 = pd.Series(l).rolling(OUT_LB).min().shift(1).values
    idx, out, i = d.index, [], 260
    while i < n:
        sg = 1 if h[i] > H55[i] else (-1 if l[i] < L55[i] else 0)
        if not sg or np.isnan(N[i]):
            i += 1
            continue
        Nn = N[i]
        en = max(H55[i], o[i]) if sg == 1 else min(L55[i], o[i])
        units = [(idx[i], en)]
        stop = en - sg * STOP_N * Nn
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
                stop = units[-1][1] - sg * STOP_N * Nn
        risk = STOP_N * Nn
        if x is None:
            t_.update(units=units, stop=stop, open_R=sum((c[-1] - u) * sg for _, u in units) / risk)
            out.append(t_)
            exit_lv = (l[n - OUT_LB:].min() if sg == 1 else h[n - OUT_LB:].max())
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
    rows, allR, lines_near, lines_in = [], [], [], []
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            trades, plan = engine(d, cost)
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
                if ku not in sent and send("%s %s · 🐢 ✅ Unidad %d/%d %s ejecutada a %s (%s). Stop de TODAS → %s." % (
                        icon, mkt, j + 1, MAX_UNITS, "compra" if t["dir"] == 1 else "venta", num(up),
                        ud.strftime("%d/%m"), num(up - t["dir"] * STOP_N * t["N"]))):
                    sent.add(ku)
            if t["status"] == "cerrada":
                kc = "c|" + kb
                if kc not in sent and send("%s %s · 🐢 %s Turtle cerrado por %s (%d unidades): %s R ≈ %s € (%s)." % (
                        icon, mkt, "🎯" if t["R"] > 0 else "🛑", t["motivo"], len(t["units"]),
                        ("%+.2f" % t["R"]).replace(".", ","), num(t["R"] * RISK_UNIT, 1), t["exit_bar"].strftime("%d/%m"))):
                    sent.add(kc)
                rows.append({"mercado": mkt, "lado": "compra" if t["dir"] == 1 else "venta", "inicio": t["start"].date(),
                             "unidades": len(t["units"]), "entrada_1": round(t["units"][0][1], 4),
                             "salida": round(t["exit_price"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                             "R": round(t["R"], 3), "resultado_eur": round(t["R"] * RISK_UNIT, 2)})
        # órdenes para mañana
        if plan["inpos"]:
            side = "compra" if plan["dir"] == 1 else "venta"
            txt = "• %s %s (DENTRO: %s, %d/%d unidades): " % (icon, mkt, side, plan["units"], MAX_UNITS)
            parts = []
            if plan["add"] is not None:
                parts.append("añadir %s stop %s (%s)" % ("buy" if plan["dir"] == 1 else "sell", num(plan["add"]),
                                                          units_line(mkt, plan["N"], plan["add"]).lower()))
            parts.append("stop de todo %s" % num(plan["protect"]))
            lines_in.append(txt + " · ".join(parts))
        else:
            N_ = plan["N"]
            near_b = plan["buy"] - plan["close"] <= NEAR_N * N_
            near_s = plan["close"] - plan["sell"] <= NEAR_N * N_
            if near_b or near_s:
                parts = []
                if near_b:
                    parts.append("buy stop %s (stop %s)" % (num(plan["buy"]), num(plan["buy"] - STOP_N * N_)))
                if near_s:
                    parts.append("sell stop %s (stop %s)" % (num(plan["sell"]), num(plan["sell"] + STOP_N * N_)))
                lines_near.append("• %s %s%s: %s · %s" % (icon, mkt, (" " + sm.vol_icon(mkt)) if sm.vol_icon(mkt) else "",
                                                          " · ".join(parts), units_line(mkt, N_, plan["close"]).lower()))
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, media %+.2f R, total %+.0f € con %g € por unidad" % (
                lab, len(x), x.R.mean(), x.R.sum() * RISK_UNIT, RISK_UNIT))
        return
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    kd = "plan|" + today
    if kd not in sent:
        msg = ["🐢 Órdenes Turtle para la próxima sesión (simulado)"]
        try:
            pb_, _d, _b, _v = sm.score(1)
            ps_, _d, _b, _v = sm.score(-1)
            msg.append("🚦 Semáforo: compras %d/4 · ventas %d/4 (solo informativo; 3-4 = 🟢 históricamente mejores)" % (pb_, ps_))
            msg.append("🌡️ 🧊 = volatilidad baja en ese mercado (históricamente mejor) · 🔥 = alta (peor)")
        except Exception:  # noqa: BLE001
            pass
        msg += ["", "Posiciones abiertas:"] + (lines_in or ["• ninguna"])
        msg += ["", "Órdenes de entrada (solo mercados a menos de 2 N de romper):"] + (lines_near or ["• ninguna"])
        msg += ["", "Quita las órdenes de entrada de los mercados que ya no salgan en la lista. Cada unidad arriesga 1,25 €."]
        if send("\n".join(msg)):
            sent.add(kd)
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
