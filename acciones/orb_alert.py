"""
Veredicto de entrada: ruptura del rango de apertura (acciones de EE. UU.) -> Telegram.

Encadena las herramientas del Day Trader skill (carpeta tools/):
  scan.py orb -> entry.py check -> exit.py plan (SL en la mitad del rango, TP a 2R)
  -> timemachine.py run (10.000... aqui 3.000 sesiones simuladas + historico de 60 dias)
y manda UN mensaje con el veredicto: ENTRAR (con entrada, SL, TP y acciones) o NO ENTRAR (y por que).
Apunta cada veredicto en orb_signals.csv para medir aciertos mas adelante.

Uso:
  python acciones/orb_alert.py            # solo actua de 10:00 a 11:59 de Nueva York (16:00-17:59 Madrid)
  python acciones/orb_alert.py --force    # a cualquier hora (para probar)
"""
import argparse
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg  # noqa: E402

MAX_OVER = 1.5          # % maximo por encima del maximo del rango (mas = llegas tarde)
MAX_CHECK = 8           # cuantas rupturas revisar a fondo
MAX_SIM = 3             # cuantas pasar por la Time Machine
SIGNALS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "orb_signals.csv")


def ampm(hhmm):
    h, m = [int(x) for x in hhmm.split(":")]
    return "%d:%02d %s" % ((h - 1) % 12 + 1, m, "AM" if h < 12 else "PM")


def fmt(x):
    return ("%.2f" % x)


def log(ny, rows):
    new = not os.path.exists(SIGNALS)
    with open(SIGNALS, "a") as f:
        if new:
            f.write("fecha_ny,accion,veredicto,entrada,sl,tp,acciones,p_tp,p_sl,hist_tp,hist_sl\n")
        for r in rows:
            f.write(",".join(str(x) for x in [ny.strftime("%Y-%m-%d %H:%M")] + r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--at", help="solo para pruebas: simular que son las HH:MM de hoy en Nueva York")
    a = ap.parse_args()
    clock = ["--now", "%s %s" % (tg.ny_now().strftime("%Y-%m-%d"), a.at)] if a.at else []
    ny = tg.ny_now()
    hora = tg.madrid_now()
    closed = tg.trading_day_name(ny.date())
    if closed:
        print("Mercado cerrado (%s): no se envia nada." % closed)
        return
    # Dos avisos al dia: 9:50-10:59 y 11:00-12:30 de Nueva York (15:50-16:59 y 17:00-18:30 Madrid).
    # Ventanas amplias porque GitHub retrasa las tareas; cada una se manda una sola vez.
    mins = ny.hour * 60 + ny.minute
    slot = "orb1" if mins < 11 * 60 else "orb2"
    if not a.force:
        if not (9 * 60 + 50 <= mins <= 12 * 60 + 30):
            print("Fuera de la ventana (son las %s en Nueva York): no se envia nada." % ny.strftime("%H:%M"))
            return
        if tg.done_today(slot, ny.date()):
            print("El aviso %s de hoy ya se mando." % slot)
            return

    # 1. Escaneo de rupturas sobre la lista
    code, scan, err = tg.tool("scan", "orb", "--symbols", ",".join(tg.WATCHLIST), "--json", "--no-write", "--quiet",
                           *(["--at", a.at] if a.at else []))
    if scan is None:
        if "closed" in err or "No session" in err or "expired" in err or "after 15:30" in err:
            print(err)
            if a.force:   # lanzado a mano: avisar igualmente de por que no hay veredicto
                tg.send("📈 %s · Veredicto de entrada\nAhora no hay veredicto: la ventana de entradas ya pasó o el "
                        "mercado está cerrado. El aviso automático llega a las 16:15 y 17:15 de Madrid." % hora)
            return
        tg.send("⚠️ %s Escaneo de acciones: sin datos.\n%s" % (hora, err[:300]))
        sys.exit(1)
    hits = scan.get("hits", [])
    counts = scan.get("counts", {})
    head = "📈 %s · Ruptura del rango de apertura\n%d de %d acciones han roto su rango." % (
        hora, len(hits), counts.get("scanned", len(tg.WATCHLIST)))

    # 2. Estado actual de cada ruptura
    reviewed, candidates = [], []
    for h in hits[:MAX_CHECK]:
        sym = h["symbol"]
        c, e, err = tg.tool("entry", "check", sym, "--json", *clock)
        if not e or e.get("status") != "triggered" or not e.get("last"):
            reviewed.append("• %s: sin datos de entrada" % sym)
            continue
        orh, orl = e["opening_range"]["high"], e["opening_range"]["low"]
        last = e["last"]["close"]
        over = (last / orh - 1) * 100
        if last < orh:
            reviewed.append("• %s: ruptura fallida, ha vuelto al rango (%s < %s)" % (sym, fmt(last), fmt(orh)))
            continue
        if over > MAX_OVER:
            reviewed.append("• %s: ya +%.1f %% sobre el rango, llegas tarde" % (sym, over))
            continue
        bar_close = (datetime.strptime(e["last"]["bar_start"], "%H:%M") + timedelta(minutes=5)).strftime("%H:%M")
        candidates.append({"sym": sym, "e": e, "orh": orh, "orl": orl, "last": last, "over": over,
                           "bar_close": bar_close})

    # 3. Plan (SL y TP) y Time Machine
    sims = []
    for cnd in candidates[:MAX_SIM]:
        sym, e = cnd["sym"], cnd["e"]
        c, plan, err = tg.tool("exit", "plan", "--symbol", sym, "--entry", "%.2f" % cnd["last"],
                               "--or-high", str(cnd["orh"]), "--or-low", str(cnd["orl"]), "--setup", "orb",
                               "--date", e["date"], "--time", ampm(cnd["bar_close"]),
                               "--stop", "or-mid", "--target", "2R", "--json", *clock)
        if not plan or plan.get("stop") is None:
            reviewed.append("• %s: no se pudo poner SL/TP (%s)" % (sym, (err or "")[:80]))
            continue
        risk = plan["entry"] - plan["stop"]
        if risk / plan["entry"] < 0.003:
            reviewed.append("• %s: el SL quedaria demasiado pegado al precio" % sym)
            continue
        c, tm, err = tg.tool("timemachine", "run", "--symbol", sym, "--entry", str(plan["entry"]),
                             "--stop", str(plan["stop"]), "--target", str(plan["target"]),
                             "--entry-time", ampm(cnd["bar_close"]), "--date", e["date"],
                             "--replays", "3000", "--json", *clock)
        if not tm or "mc" not in tm:
            reviewed.append("• %s: la simulacion no pudo correr" % sym)
            continue
        mc, hist = tm["mc"], tm.get("history", {})
        qty = int(min(tg.RISK / risk, tg.ACCOUNT / plan["entry"]))
        edge = mc["p_target"] - mc["p_stop"]
        hist_ok = hist.get("triggered", 0) < 8 or hist.get("target", 0) >= hist.get("stop", 0)
        sims.append({"sym": sym, "plan": plan, "risk": risk, "qty": qty, "mc": mc, "hist": hist,
                     "edge": edge, "ok": edge > 0 and hist_ok and qty >= 1, "over": cnd["over"]})
        reviewed.append("• %s: TP antes %d %% · SL antes %d %% · historico %d TP / %d SL" % (
            sym, round(mc["p_target"] * 100), round(mc["p_stop"] * 100), hist.get("target", 0), hist.get("stop", 0)))

    best = max([s for s in sims if s["ok"]], key=lambda s: s["edge"], default=None)
    rows = []
    if best:
        p, mc, hist = best["plan"], best["mc"], best["hist"]
        lines = [
            "✅ VEREDICTO: ENTRAR · COMPRA %s" % best["sym"],
            "",
            "Entrada %s · SL %s · TP %s (2:1)" % (fmt(p["entry"]), fmt(p["stop"]), fmt(p["target"])),
            "%d acciones · pérdida máxima ~%.0f $ si salta el SL" % (best["qty"], best["qty"] * best["risk"]),
            "Cerrar como tarde a las %s de Madrid aunque no toque nada." % tg.ny_to_madrid(p.get("flat_by", "15:55")),
            "",
            "Por qué: sigue %s %% por encima del rango sin darse la vuelta; en 3.000 sesiones simuladas toca "
            "antes el TP (%d %%) que el SL (%d %%); en sus últimos 60 días esta regla dio %d TP y %d SL." % (
                ("%.1f" % best["over"]).replace(".", ","), round(mc["p_target"] * 100), round(mc["p_stop"] * 100),
                hist.get("target", 0), hist.get("stop", 0)),
        ]
    else:
        lines = ["⛔ VEREDICTO: NO ENTRAR", ""]
        if not hits:
            lines.append("Por qué: ninguna acción de la lista ha roto su rango de apertura.")
        elif not candidates:
            lines.append("Por qué: las rupturas que hubo ya han fallado o han corrido demasiado.")
        else:
            lines.append("Por qué: las rupturas vivas tienen más probabilidad de tocar antes el SL que el TP.")
    if reviewed:
        lines += ["", "Revisadas:"] + reviewed[:10]
    lines += ["", "Veredicto de la estrategia, no asesoramiento financiero. Pruébalo en demo."]
    for s in sims:
        rows.append([s["sym"], "ENTRAR" if best and s is best else "NO", fmt(s["plan"]["entry"]),
                     fmt(s["plan"]["stop"]), fmt(s["plan"]["target"]), s["qty"],
                     round(s["mc"]["p_target"], 3), round(s["mc"]["p_stop"], 3),
                     s["hist"].get("target", 0), s["hist"].get("stop", 0)])
    if not rows:
        rows.append(["-", "NO", "", "", "", "", "", "", "", ""])
    log(ny, rows)
    ok = tg.send(head + "\n\n" + "\n".join(lines))
    if ok and not a.force:
        tg.mark_done(slot, ny.date())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
