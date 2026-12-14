"""
Bot SIMULADO de PULLBACKS y RETESTEOS en velas DIARIAS -> Telegram.  (dic. 2026)

Mercados del bot de rupturas (usa sus listas, descargas y mensajes de rupturas_bot.py). SOLO COMPRAS.
Dos estrategias, cada una con su propia operacion por mercado:

  PULLBACK: en tendencia alcista (cierre por encima de la EMA 200), el cierre cae 3 ATR por debajo del cierre
            mas alto de las ultimas 20 velas (el dia que lo cruza).
  RETESTEO: el precio cerro por encima del maximo de 55 dias y, entre 2 y 20 velas despues, vuelve a tocar ese
            nivel por arriba y cierra encima (con el cierre por encima de la EMA 200).

  Ambas: COMPRA a mercado en la apertura siguiente. SL: minimo de las 3 ultimas velas (en el retesteo, o el
  nivel roto si queda mas abajo). Sin TP: stop dinamico a 8 ATR del mejor cierre, maximo 250 velas.
  Si abre por debajo del stop, sale a la apertura.

Backtest 1995-hoy (19 mercados, costes, dia a dia sin mirar el futuro; ajustes elegidos con 1995-2010):
  Pullback: +2,76 / +2,44 R por operacion (1995-2010 / 2011-hoy), ~30 operaciones/año, ~380 €/año a 5 €;
            entrar al azar en tendencia con la misma salida da +1,49 / +1,13 R. Positivo en 17 de 19 mercados.
  Retesteo: +2,08 / +1,91 R, ~30 operaciones/año, ~300 €/año. Positivo en 18 de 19 mercados.
  Las dos juntas en la cuenta (bots afinados y reglas E/A x0,25): ratio de 6,42 / 11,62 a 6,79 / 12,62.
  RSI 3 (dic. 2026, "doble RSI" afinado): el RSI(3) cae por debajo de 10 con el cierre sobre la EMA 200; SL en el
            minimo de 10 velas; misma salida. +3,42 / +4,12 R, ~17 operaciones/año, ~325 €/año; al azar con la
            misma salida +1,52 / +0,96 R. En la cuenta: ratio 5,12 / 10,14 -> 5,44 / 11,20.
  Pullback + RSI 3 (dic. 2026, combinacion afinada): caida de 2,5 ATR desde el maximo cierre de 20 dias y RSI(3) < 10
            en los mismos 3 dias, sobre la EMA 200; SL en el minimo de 5 velas; misma salida. +4,23 / +5,08 R,
            ~12 operaciones/año, ~295 €/año; al azar con la misma salida +1,58 / +0,99 R. En la cuenta continua
            10,8 / 16,2 -> 11,1 / 19,7; en una cuenta nueva la ganancia tipica a 2 años sube ~+170 €.
Aciertan ~1 de cada 6: casi todo el beneficio viene de pocas operaciones muy grandes. Riesgo: 5 € por operacion.

Uso:
  python pullback_bot.py              # una pasada
  python pullback_bot.py --test       # mensaje de prueba a Telegram
  python pullback_bot.py --backtest   # resultado con los datos descargados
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
KINDS = ("Pullback", "Retesteo", "RSI 3", "Pullback + RSI 3")
SKIPGAP = ("RSI 3", "Pullback + RSI 3")   # si abre casi en el stop, no se entra (el aviso lo dice)
ON_KEY = {"RSI 3": "rsi_on", "Pullback + RSI 3": "doble_on"}   # estrategias añadidas despues: cuentan desde que se activan
SKIP = set()
PB_ATR, PB_LOOK = 3.0, 20                   # pullback: caida en ATR desde el maximo cierre de 20 velas
RT_LOOK, RT_WIN = 55, 20                    # retesteo: maximo de 55 dias, hasta 20 velas despues de romperlo
SL_BARS, BUF, TRAIL_ATR, MAX_BARS = 3, 0.0, 8.0, 250
LOOSE_R, LOOSE_ATR = 5.0, 12.0     # al ir +5R, el stop dinamico pasa de 8 a 12 ATR
RSI_N, RSI_MAX, RSI_SL_BARS = 3, 10, 10
SKIP_GAP_RSI = True
DB_ATR, DB_WIN, DB_SL_BARS = 2.5, 3, 5   # "Pullback + RSI 3": caida de 2,5 ATR y RSI(3)<10 en los mismos 3 dias; SL minimo 5 velas        # "RSI 3": RSI(3) por debajo de 10, SL en el minimo de 10 velas
STATE, TRADES = "pullback_state.json", "pullback_trades.csv"
num, send, size_line = rb.num, rb.send, rb.size_line
ICON = {"Pullback": "↩️", "Retesteo": "🔁", "RSI 3": "📉", "Pullback + RSI 3": "🎯"}


def _atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def signals(d, kind):
    """Devuelve (señal, base del stop, nivel) por vela, calculados con datos hasta el cierre de cada vela."""
    C, H, L = d.close, d.high, d.low
    A = _atr(d)
    up = C > C.ewm(span=200, adjust=False).mean()
    if kind == "Pullback":
        dd = (C.rolling(PB_LOOK).max() - C) / A
        sig = up & (dd >= PB_ATR) & (dd.shift() < PB_ATR)
        ext = L.rolling(SL_BARS).min()
        lvl = C.rolling(PB_LOOK).max()
    elif kind == "Pullback + RSI 3":
        dd = (C.rolling(PB_LOOK).max() - C) / A
        pbs = up & (dd >= DB_ATR) & (dd.shift() < DB_ATR)
        dl = C.diff()
        u = dl.clip(lower=0).ewm(alpha=1 / RSI_N, adjust=False).mean()
        dn = (-dl.clip(upper=0)).ewm(alpha=1 / RSI_N, adjust=False).mean()
        r = 100 - 100 / (1 + u / dn)
        rs = up & (r < RSI_MAX) & ~(r.shift() < RSI_MAX)
        w_pb = pbs.astype(float).rolling(DB_WIN, min_periods=1).max() > 0
        w_rs = rs.astype(float).rolling(DB_WIN, min_periods=1).max() > 0
        sig = up & w_pb & w_rs & (pbs | rs)
        ext = L.rolling(DB_SL_BARS).min()
        lvl = r
    elif kind == "RSI 3":
        dl = C.diff()
        u = dl.clip(lower=0).ewm(alpha=1 / RSI_N, adjust=False).mean()
        dn = (-dl.clip(upper=0)).ewm(alpha=1 / RSI_N, adjust=False).mean()
        r = 100 - 100 / (1 + u / dn)
        sig = up & (r < RSI_MAX) & ~(r.shift() < RSI_MAX)
        ext = L.rolling(RSI_SL_BARS).min()
        lvl = r
    else:
        hh = H.rolling(RT_LOOK).max().shift(1)
        brk = C > hh
        lvl = hh.where(brk).ffill(limit=RT_WIN)
        bday = pd.Series(np.where(brk, np.arange(len(C)), np.nan), index=C.index).ffill(limit=RT_WIN)
        age = np.arange(len(C)) - bday
        sig = up & lvl.notna() & (age >= 2) & (L <= lvl) & (C > lvl)
        ext = pd.concat([L.rolling(SL_BARS).min(), lvl], axis=1).min(axis=1)
    return sig.fillna(False).values.astype(bool), ext.values, lvl.values, A.values


def engine(d, cost, kind="Pullback"):
    """Devuelve (operaciones, senal_pendiente) como los demas bots diarios."""
    sig, ext, lvl, a = signals(d, kind)
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    idx, n, out, pos = d.index, len(d), [], None
    for t in range(212, n):
        if pos is not None:
            s = pos
            if l[t] <= s["cur_stop"]:
                px = min(o[t], s["cur_stop"]) if t > s["_e"] else s["cur_stop"]
                why = "stop dinámico" if s["cur_stop"] > s["stop"] + 1e-12 else "stop inicial"
                s.update(status="cerrada", exit_bar=idx[t], R=(px - s["entry"]) / s["risk"] - 2 * cost * s["entry"] / s["risk"],
                         motivo=why, open_R=None)
                pos = None
                continue
            s["_best"] = max(s["_best"], c[t])
            tr_ = LOOSE_ATR if s["_best"] >= s["entry"] + LOOSE_R * s["risk"] else TRAIL_ATR   # dic. 2026: deja correr las grandes
            s["cur_stop"] = max(s["cur_stop"], s["_best"] - tr_ * a[t])
            s["open_R"] = (c[t] - s["entry"]) / s["risk"]
            if t - s["_e"] + 1 >= MAX_BARS:
                s.update(status="cerrada", exit_bar=idx[t], R=(c[t] - s["entry"]) / s["risk"] - 2 * cost * s["entry"] / s["risk"],
                         motivo="tiempo máximo (%d velas)" % MAX_BARS, open_R=None)
                pos = None
            continue
        if not sig[t] or np.isnan(a[t]) or np.isnan(ext[t]):
            continue
        stop = ext[t] - BUF * a[t]
        if t == n - 1:          # señal en la ultima vela cerrada: entrada en la proxima apertura
            if c[t] - stop < 0.2 * a[t] and kind not in SKIPGAP:
                stop = c[t] - 0.3 * a[t]
            return out, dict(dir=1, level=lvl[t], stop_ref=stop, ref_price=c[t], signal_bar=idx[t], atr=a[t], kind=kind)
        entry = o[t + 1]
        if entry - stop < 0.2 * a[t]:       # abre casi en el stop (o por debajo)
            if kind in SKIPGAP and SKIP_GAP_RSI:
                continue                      # RSI 3: no se entra (el aviso ya lo dice)
            stop = entry - 0.3 * a[t]         # Pullback y Retesteo: se entra igual con un stop de 0,3 ATR
        pos = dict(signal_bar=idx[t], entry_bar=idx[t + 1], dir=1, level=lvl[t], entry=entry, stop=stop, cur_stop=stop,
                   risk=entry - stop, atr=a[t], status="abierta", exit_bar=None, R=None, motivo=None, open_R=None,
                   kind=kind, _e=t + 1, _best=entry)
        out.append(pos)
    return out, None


def msg_signal(mkt, icon, p, mult=1.0):
    risk = RISK * mult
    dist = p["ref_price"] - p["stop_ref"]
    k = p["kind"]
    if k == "Pullback":
        why_line = "Ha caído %g ATR desde el cierre más alto de 20 días (%s) dentro de una tendencia alcista." % (
            PB_ATR, num(p["level"]))
        porque = "Por qué: en tendencia alcista, las caídas fuertes y rápidas suelen recuperarse."
    elif k == "Pullback + RSI 3":
        why_line = "Doble sobreventa: ha caído %g ATR desde el máximo de 20 días y el RSI(3) ha bajado de %d en los mismos %d días, en tendencia alcista." % (
            DB_ATR, RSI_MAX, DB_WIN)
        porque = "Por qué: cuando dos señales de sobreventa distintas coinciden en tendencia, el rebote suele ser mucho más fuerte (backtest: ~3 veces más que entrar al azar)."
    elif k == "RSI 3":
        why_line = "El RSI(3) ha caído a %s (por debajo de %d) dentro de una tendencia alcista (sobre la EMA 200)." % (
            num(p["level"], 1), RSI_MAX)
        porque = "Por qué: en tendencia alcista, las sobreventas extremas suelen rebotar y a veces arrancan tramos largos."
    else:
        why_line = "Rompió el máximo de 55 días (%s) y ha vuelto a tocarlo por arriba, cerrando encima." % num(p["level"])
        porque = "Por qué: el nivel roto suele hacer de soporte cuando el precio vuelve a él."
    return sm.with_line("\n".join([
        "%s %s · %s (simulado)" % (icon, k, mkt),
        rb.arriesga(risk),
        "",
        "Señal: 🟢 COMPRA a mercado en la próxima apertura",
        why_line,
        "SL inicial %s (a %s del cierre %s)" % (num(p["stop_ref"]), num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%g ATR) del mejor cierre (a 12 ATR cuando vaya +5R); o trailing de MT5 a unos %s puntos." % (
            num(TRAIL_ATR * p["atr"]), TRAIL_ATR, num(TRAIL_ATR * p["atr"], 0)),
        size_line(mkt, dist, p["ref_price"], risk),
    ] + ([
        "⚠️ Si abre por debajo de %s (casi en el stop), NO entres: la señal se anula." % num(p["stop_ref"] + 0.2 * p["atr"])
    ] if k in SKIPGAP else []) + [
        "",
        porque + " Acierta ~1 de cada 6, pero las buenas suelen ser muy grandes. Solo en demo.",
    ]), 1, mkt=mkt)


def _ent(full):
    """Avisos que en modo sencillo no se mandan (entradas, stops)."""
    return rb.ssend(full, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("↩️ Prueba: el bot de pullbacks y retesteos funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("↩️ Bot de pullbacks y retesteos en marcha (simulado), en velas diarias y solo compras:\n"
             "• Pullback: caída de 3 ATR dentro de una tendencia alcista.\n"
             "• Retesteo: vuelta al máximo de 55 días recién roto.\n"
             "• RSI 3: el RSI(3) cae por debajo de 10 en tendencia alcista.\n"
             "• Pullback + RSI 3: las dos sobreventas a la vez (más fuerte).\n"
             "Entrada en la apertura, stop dinámico y 5 € por operación. Te avisaré de cada operación que entre "
             "o se cierre en tu cuenta virtual.")
    if not first and not a.backtest and not st.get("rsi_on"):
        send("📉 Nueva estrategia en el bot de pullbacks: RSI 3 (simulado). Compra cuando el RSI(3) cae por debajo de 10 "
             "dentro de una tendencia alcista (sobre la EMA 200), SL en el mínimo de 10 velas, stop dinámico de 8 ATR y "
             "5 € por operación. Te avisaré de cada operación que entre o se cierre en tu cuenta virtual.")
    st["rsi_on"] = st.get("rsi_on") or datetime.now(timezone.utc).isoformat()
    if not first and not a.backtest and not st.get("doble_on"):
        send("🎯 Nueva estrategia en el bot de pullbacks: Pullback + RSI 3 (simulado). Compra cuando coinciden en 3 días una "
             "caída de 2,5 ATR desde el máximo de 20 días y el RSI(3) por debajo de 10, en tendencia alcista. SL en el mínimo "
             "de 5 velas, stop dinámico de 8 ATR (12 ATR al ir +5R) y 5 € por operación.")
    st["doble_on"] = st.get("doble_on") or datetime.now(timezone.utc).isoformat()
    rows, moves, allR = [], [], {k: [] for k in KINDS}
    cclosed = rb.coord_closed("pullback")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        if mkt in SKIP:
            continue
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            res = {kind: engine(d, cost, kind) for kind in KINDS}
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        for kind, (trades, pending) in res.items():
            trades = [t for t in trades if rb.allowed(mkt, t["dir"])]
            if a.backtest:
                r = np.array([t["R"] for t in trades if t["status"] == "cerrada"])
                if len(r):
                    hh = len(r) // 2
                    print("%-9s %-13s %3d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                        kind, mkt, len(r), (r > 0).mean() * 100, r.mean(), r[:hh].mean() if hh else np.nan, r[hh:].mean()))
                allR[kind] += [(t["entry_bar"], t["R"]) for t in trades if t["status"] == "cerrada"]
                continue
            ic = ICON[kind]
            base = "%s|%s|" % (mkt, kind)
            k_on = pd.Timestamp(st[ON_KEY[kind]]) if kind in ON_KEY else start
            if pending and pending["signal_bar"] + close_after >= k_on:
                tm = 1.0
                rsi = kind in SKIPGAP      # puede anularse si abre casi en el stop: en modo sencillo se avisa al entrar
                key = ("p|" if rsi else "s|") + base + pending["signal_bar"].strftime("%Y-%m-%d")
                if key not in sent and rb.ssend(msg_signal(mkt, ic + " " + icon, pending, tm),
                                                None if rsi else rb.nota_nueva(icon, mkt, kind, 1, RISK * tm)):
                    sent.add(key)
            t0 = k_on
            for t in trades:
                if t["signal_bar"] + close_after < t0:
                    continue
                kb = base + t["signal_bar"].strftime("%Y-%m-%d")
                tm = 1.0
                if "s|" + kb not in sent:
                    p_ = dict(dir=1, level=t["level"], stop_ref=t["stop"], ref_price=t["entry"],
                              signal_bar=t["signal_bar"], atr=t["atr"], kind=kind)
                    if rb.ssend(msg_signal(mkt, ic + " " + icon, p_, tm),
                                rb.nota_nueva(icon, mkt, kind, 1, RISK * tm, "ya ha entrado")):
                        sent.add("s|" + kb)
                if "e|" + kb not in sent and _ent("%s %s · %s ✅ Entrada simulada a %s (apertura del %s). SL inicial %s · "
                                                   "sin TP (stop dinámico)." % (icon, mkt, kind, num(t["entry"]),
                                                                                  t["entry_bar"].strftime("%d/%m"), num(t["stop"]))):
                    sent.add("e|" + kb)
                if kb in cclosed:          # el coordinador ya te mandó cerrarla
                    stops.pop(kb, None)
                    continue
                if t["status"] == "abierta":
                    prev = stops.get(kb, t["stop"])
                    if abs(t["cur_stop"] - prev) > 1e-9:
                        moves.append((kb, "%s %s %s: SL → %s (antes %s) · va %s R" % (
                            icon, mkt, kind, num(t["cur_stop"]), num(prev),
                            ("%+.1f" % (t["open_R"] or 0)).replace(".", ",")), t["cur_stop"]))
                    stops.setdefault(kb, t["stop"])
                else:
                    stops.pop(kb, None)
                    if "c|" + kb not in sent and rb.ssend(
                            "%s %s · %s %s Operación cerrada por %s: %s R (%s)." % (
                                icon, mkt, kind, "🎯" if t["R"] > 0 else "🛑", t["motivo"],
                                ("%+.2f" % t["R"]).replace(".", ","), t["exit_bar"].strftime("%d/%m")),
                            rb.nota_cerrada(icon, mkt, kind, 1, t["R"], RISK * tm, t.get("motivo"))):
                        sent.add("c|" + kb)
                    rows.append({"estrategia": kind, "mercado": mkt, "senal": t["signal_bar"].date(),
                                 "entrada": round(t["entry"], 4), "sl_inicial": round(t["stop"], 4),
                                 "cierre": t["exit_bar"].date(), "motivo": t["motivo"], "R": round(t["R"], 3),
                                 "riesgo_eur": RISK * tm, "resultado_eur": round(t["R"] * RISK * tm, 2)})
    if a.backtest:
        for kind in KINDS:
            b = pd.DataFrame(allR[kind], columns=["t", "R"])
            for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
                print("%s %s: %d operaciones, media %+.2f R, total %+.0f € con 5 € por operacion" % (
                    kind, lab, len(x), x.R.mean(), x.R.sum() * RISK))
        return
    if moves:
        if _ent("🔧 Actualiza tus stops (pullbacks y retesteos, simulado):\n" + "\n".join(m[1] for m in moves)):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops, "rsi_on": st["rsi_on"], "doble_on": st["doble_on"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
