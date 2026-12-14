"""
Bot SIMULADO de ROTURA DE SOPORTES Y RESISTENCIAS en velas DIARIAS -> Telegram.

Mismos 14 mercados que el bot de rupturas (usa sus listas, descargas y mensajes de rupturas_bot.py).
Regla (version "ROTURA Y RETESTEO", 3.a ronda dic. 2026):
  Nivel = zona con al menos 2 giros (maximos/minimos de swing de 3 velas a cada lado, ya confirmados)
  a menos de 1 ATR entre si. Resistencia = nivel mas cercano por encima.
  1) Rotura: la vela cierra por encima de la resistencia (la anterior cerraba por debajo) y sobre su EMA 200.
  2) Retesteo: en los 20 dias siguientes el precio vuelve a tocar el nivel roto (a menos de 0,1 ATR) y cierra
     por encima. Si antes cierra 0,5 ATR por debajo, se descarta. Se vigilan todas las roturas recientes a la vez
     y entra la primera que se retestea (simulacion dia a dia, igual que en vivo).
  Entrada en la apertura siguiente al retesteo. SL inicial: 0,1 ATR por debajo del nivel. SOLO COMPRAS.
  Sin TP: stop dinamico a 8 ATR del mejor cierre (solo se mueve a favor), maximo 250 velas.

  3.a ronda (dic. 2026): el motor anterior elegia la rotura mas antigua que acababa retesteandose, lo que en vivo
  no se puede saber (un 19 % de sus avisos desaparecian luego del historial) y ademas sus ventas no permitidas
  bloqueaban compras. Con el motor nuevo, backtest 1995-hoy (17 mercados): +2,77 / +3,56 R por operacion
  (1995-2010 / 2011-hoy), ~67 operaciones/año, ~1.090 €/año a 5 €; los ajustes antiguos, simulados igual,
  daban +1,12 / +0,89 R y ~550 €/año. En la cuenta: ratio 6,79 / 9,89 -> 5,44 / 10,62 (mas euros, algo mas de
  caida antes de 2011). Ojo: entrar al azar en tendencia con la misma salida da parecido; casi todo el
  beneficio viene de dejar correr las operaciones.
Riesgo: 3,75 € por operacion (0,375 % del saldo; dic. 2026, antes 5 €).

Uso:
  python soportes_bot.py              # una pasada
  python soportes_bot.py --test       # mensaje de prueba a Telegram
  python soportes_bot.py --backtest   # resultado con los datos descargados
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

RISK = 3.75   # dic. 2026: de 5 a 3,75 € (0,375 % del saldo). Con el riesgo en % del saldo (cuenta.py), backtest de toda
#              la cuenta: crecimiento casi igual (108/117 %/año en 1995-2010 / 2011-hoy) y peor caída de -25/-42 % a
#              -21/-32 % (junto con Order Blocks a 2,5 €). Era el bot que más empujaba las caídas.
KP, LOOKBACK_PIV, TOL, TRAIL_ATR, MAX_BARS = 3, 80, 1.0, 8.0, 250
LOOSE_R, LOOSE_ATR = 5.0, 12.0     # al ir +5R, el stop dinamico pasa de 8 a 12 ATR
RETEST_WIN, PROX, STOP_ATR = 20, 0.1, 0.1
STATE, TRADES = "soportes_state.json", "soportes_trades.csv"
num, send, size_line = rb.num, rb.send, rb.size_line


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean().values


def levels(d):
    """Soporte y resistencia mas cercanos (con >= 2 toques) en cada vela, usando solo pivotes ya confirmados."""
    h, l, c = d.high.values, d.low.values, d.close.values
    a, n = atr(d), len(d)
    piv, sup, res = [], np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        j = i - KP
        if j >= KP:
            if h[j] == h[j - KP:j + KP + 1].max():
                piv.append(h[j])
            if l[j] == l[j - KP:j + KP + 1].min():
                piv.append(l[j])
        if len(piv) < 4 or np.isnan(a[i]):
            continue
        p = np.array(piv[-LOOKBACK_PIV:])
        strong = p[(np.abs(p[:, None] - p[None, :]) <= TOL * a[i]).sum(axis=1) >= 2]
        below, above = strong[strong < c[i]], strong[strong > c[i]]
        if len(below):
            sup[i] = below.max()
        if len(above):
            res[i] = above.min()
    return sup, res, a


def engine(d, cost):
    """Simulacion DIA A DIA (como en vivo). Devuelve (operaciones, senal_pendiente); la senal es la vela del RETESTEO.
    Se vigilan a la vez todas las roturas recientes; entra la primera que se retestea. Una operacion a la vez.
    Solo compras (dic. 2026)."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    sup, res, a = levels(d)
    ema = d.close.ewm(span=200, adjust=False).mean().values
    idx, n, out, pend, pos = d.index, len(d), [], [], None
    for i in range(210, n):
        if pos is not None:
            s = pos
            if l[i] <= s["cur_stop"]:
                px = min(o[i], s["cur_stop"]) if i > s["_e"] else s["cur_stop"]   # si abre con hueco, sale a la apertura
                why = "stop dinámico" if s["cur_stop"] > s["stop"] + 1e-12 else "stop inicial"
                s.update(status="cerrada", exit_bar=idx[i], R=(px - s["entry"]) / s["risk"] - 2 * cost * s["entry"] / s["risk"],
                         motivo=why, open_R=None)
                pos = None
                continue
            s["_best"] = max(s["_best"], c[i])
            tr_ = LOOSE_ATR if s["_best"] >= s["entry"] + LOOSE_R * s["risk"] else TRAIL_ATR   # dic. 2026: deja correr las grandes
            s["cur_stop"] = max(s["cur_stop"], s["_best"] - tr_ * a[i])
            s["open_R"] = (c[i] - s["entry"]) / s["risk"]
            if i - s["_e"] + 1 >= MAX_BARS:
                s.update(status="cerrada", exit_bar=idx[i], R=(c[i] - s["entry"]) / s["risk"] - 2 * cost * s["entry"] / s["risk"],
                         motivo="tiempo máximo (%d velas)" % MAX_BARS, open_R=None)
                pos = None
            continue
        # 1) roturas que esperan su retesteo
        sig, keep = None, []
        for lvl, i0 in pend:
            if i - i0 > RETEST_WIN:
                continue
            if sig is None and l[i] <= lvl + PROX * a[i] and c[i] > lvl:
                sig = lvl
                continue
            if c[i] < lvl - 0.5 * a[i]:
                continue
            keep.append((lvl, i0))
        pend = keep
        # 2) rotura nueva de una resistencia (con el cierre sobre la EMA 200)
        R_ = res[i - 1]
        if not np.isnan(R_) and c[i] > R_ and c[i - 1] <= R_ and c[i] > ema[i]:
            pend.append((R_, i))
        if sig is None:
            continue
        stop = sig - STOP_ATR * a[i]
        if i == n - 1:      # retesteo en la ultima vela cerrada: entrada en la proxima apertura
            if c[i] - stop <= 0.2 * a[i]:
                stop = c[i] - 0.3 * a[i]
            return out, dict(dir=1, level=sig, stop_ref=stop, ref_price=c[i], signal_bar=idx[i], atr=a[i])
        e = i + 1
        entry = o[e]
        if entry - stop <= 0.2 * a[i]:
            stop = entry - 0.3 * a[i]
        pend = []
        pos = dict(signal_bar=idx[i], entry_bar=idx[e], dir=1, level=sig, entry=entry, stop=stop, cur_stop=stop,
                   risk=entry - stop, atr=a[i], status="abierta", exit_bar=None, R=None, motivo=None, open_R=None,
                   _e=e, _best=entry)
        out.append(pos)
    return out, None


def msg_signal(mkt, icon, p, mult=1.0):
    risk = RISK * mult
    lado = "🟢 COMPRA" if p["dir"] == 1 else "🔴 VENTA"
    dist = abs(p["ref_price"] - p["stop_ref"])
    return sm.with_line("\n".join([
        "%s Soporte/resistencia · %s (simulado)" % (icon, mkt),
        rb.cross_line(mult),
        rb.arriesga(risk),
        "",
        "Señal: %s a mercado en la próxima apertura" % lado,
        "Rompió la %s en %s y ahora ha vuelto a tocarla y ha cerrado %s (retesteo)." % (
            "resistencia" if p["dir"] == 1 else "zona de soporte", num(p["level"]), "por encima" if p["dir"] == 1 else "por debajo"),
        "SL inicial ≈ %s (0,1 ATR por debajo del nivel; a %s del cierre %s)" % (
            num(p["stop_ref"]), num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%s ATR) del mejor cierre (a 12 ATR cuando vaya +5R); o trailing de MT5 a unos %s puntos." % (
            num(TRAIL_ATR * p["atr"]), num(TRAIL_ATR, 0), num(TRAIL_ATR * p["atr"], 0)),
        size_line(mkt, dist, p["ref_price"], risk),
        "",
        "Por qué: rotura y retesteo de un nivel con al menos 2 giros, a favor de la EMA 200. Acierta ~1 de cada 4, "
        "pero las buenas suelen ser grandes. Solo en demo.",
    ]), p["dir"], mkt=mkt)


def _ent(full):
    """Avisos que en modo sencillo no se mandan (entradas, órdenes, stops)."""
    return rb.ssend(full, None)


def _clo(t, mkt, icon, risk, full):
    return rb.ssend(full, rb.nota_cerrada(icon, mkt, "Soportes", t["dir"], t["R"], risk, t.get("motivo")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de rb.MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📐 Prueba: el bot de soportes y resistencias (17 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    if not first and "r375" not in st and not a.backtest:
        send("📐 Ajuste (dic. 2026): el bot de soportes pasa de 5 € a 3,75 € por operación (con el riesgo en % del saldo, "
             "la cuenta gana casi lo mismo y su peor caída baja de -42 % a -32 % en el backtest).")
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first and not a.backtest:
        send("📐 Bot de soportes y resistencias en marcha (simulado): roturas de niveles en velas diarias en los "
             "17 mercados, con stop dinámico y 3,75 € por operación. Te avisaré de cada señal, entrada y cierre, y en un "
             "solo mensaje diario de los stops que haya que mover.")
    rows, moves, allR = [], [], []
    cclosed = rb.coord_closed("soportes")
    for k, (mkt, sym, cost, close_after, icon) in enumerate(rb.MARKETS):
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            trades, pending = engine(d, cost)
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
                                                rb.nota_nueva(icon, mkt, "Soportes", pending["dir"], RISK * rb.cross_mult(xf, pending["signal_bar"], pending["dir"]))):
                sent.add(key)
        for t in trades:
            if t["signal_bar"] + close_after < start:
                continue
            kb = base + t["signal_bar"].strftime("%Y-%m-%d")
            tm = rb.cross_mult(xf, t["signal_bar"], t["dir"])
            if "s|" + kb not in sent:
                p_ = dict(dir=t["dir"], level=t["level"], stop_ref=t["stop"], ref_price=t["entry"],
                          signal_bar=t["signal_bar"], atr=t["atr"])
                if rb.ssend(msg_signal(mkt, icon, p_, tm), rb.nota_nueva(icon, mkt, "Soportes", t["dir"], RISK * tm, "ya ha entrado")):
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
                if "c|" + kb not in sent and _clo(t, mkt, icon, RISK * tm, "%s %s · 📐 %s Operación cerrada por %s: %s R (%s)." % (
                        icon, mkt, "🎯" if t["R"] > 0 else "🛑", t["motivo"], ("%+.2f" % t["R"]).replace(".", ","),
                        t["exit_bar"].strftime("%d/%m"))):
                    sent.add("c|" + kb)
                rows.append({"mercado": mkt, "lado": "compra" if t["dir"] == 1 else "venta",
                             "senal": t["signal_bar"].date(), "nivel": round(t["level"], 4),
                             "entrada": round(t["entry"], 4), "sl_inicial": round(t["stop"], 4),
                             "cierre": t["exit_bar"].date(), "motivo": t["motivo"], "R": round(t["R"], 3),
                             "riesgo_eur": RISK * tm, "resultado_eur": round(t["R"] * RISK * tm, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, media %+.2f R, total %+.0f € con %g € por operacion" % (
                lab, len(x), x.R.mean(), x.R.sum() * RISK, RISK))
        return
    if moves:
        if _ent("🔧 Actualiza tus stops (soportes y resistencias, simulado):\n" + "\n".join(m[1] for m in moves)):
            for kb, _, val in moves:
                stops[kb] = val
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops, "r375": True}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
