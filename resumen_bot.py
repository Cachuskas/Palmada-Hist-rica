"""
CUENTA VIRTUAL + RESUMEN DIARIO de todos los bots -> Telegram (sobre las 23:00 de Madrid).

Lleva una cuenta simulada que empieza con 1.000 € el dia que se pone en marcha y le suma o resta el resultado
en euros de cada operacion que cierran los bots, con el mismo riesgo que dicen sus avisos:
  Rupturas S1/S5 (2,5 € o 7,5 € con confluencia), Soportes (5 €), Order Blocks (5 €), 52 semanas (5 €)
  (en S1, Soportes, OB y 52 semanas: x2 con cruce de EMAs 12/26 reciente, x0,8 sin el),
  Rebotes RSI(2) (15 €), Kevin/impulsos (10 €) y Criptos 4h S1-S5 (5 €).
Solo cuentan las operaciones cuya senal es posterior al inicio de la cuenta. No opera nada: todo es simulado.

Mensaje diario: saldo, ganancia desde el inicio y desde el ultimo resumen, flotante de las abiertas, peor caida,
operaciones abiertas por bot, total de operaciones, % de acierto, ranking de estrategias, mejor y peor
estrategia, mayor beneficio y mayor perdida (y que estrategia los dio), y la racha actual.

Uso:
  python resumen_bot.py           # manda el resumen de hoy si no se ha mandado ya
  python resumen_bot.py --forzar  # lo manda aunque ya se haya mandado hoy
  python resumen_bot.py --test    # mensaje de prueba
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb

START_BALANCE = 1000.0
STATE = "resumen_state.json"
SOPORTES, OB, MAX52, REBOTES, KEVIN = 5.0, 5.0, 5.0, 15.0, 10.0
CRYPTO_RISK = 5.0
num, send = rb.num, rb.send


def eur(x, sign=True):
    s = ("%+.2f" if sign else "%.2f") % x
    return s.replace(".", ",") + " €"


def collect(start):
    """Lista de operaciones (cerradas y abiertas) de todos los bots con senal desde 'start'."""
    rows, errors, cache = [], [], {}

    def get(sym, ca):
        if sym not in cache:
            cache[sym] = rb.fetch(sym, ca)
        return cache[sym]

    def add(bot, mkt, sig, t, risk_e, status, R=None, open_R=None, exit_=None):
        if pd.Timestamp(sig) < start:
            return
        rows.append(dict(bot=bot, mercado=mkt, senal=pd.Timestamp(sig), status=status, eur_riesgo=risk_e,
                         R=R, open_R=open_R, cierre=pd.Timestamp(exit_) if exit_ is not None else None))

    # ---------- bots diarios que comparten mercados con rupturas
    mods = {}
    for name in ("soportes_bot", "ob_bot", "max52_bot", "rebotes_bot"):
        try:
            mods[name] = __import__(name)
        except Exception as e:  # noqa: BLE001
            errors.append("%s no está en el repo (%s)" % (name, str(e)[:40]))
    for mkt, sym, cost, ca, icon in rb.MARKETS:
        try:
            raw = get(sym, ca)
        except Exception as e:  # noqa: BLE001
            errors.append("%s: sin datos (%s)" % (mkt, str(e)[:40]))
            continue
        xr = rb.ema_cross_recent(raw)
        try:
            d, res, conf = rb.run(raw, cost)
            xd = rb.ema_cross_recent(d)
            for strat, (trades, _p, _rr, _am) in res.items():
                for t in trades:
                    c = conf.get(t["signal_bar"], 0) == t["dir"]
                    add("Rupturas " + strat[:2], mkt, t["signal_bar"], t,
                        rb.risk_for(strat, c, rb.cross_mult(xd, t["signal_bar"], t["dir"])),
                        t["status"], t["R"], t.get("open_R"), t["exit_bar"])
        except Exception as e:  # noqa: BLE001
            errors.append("Rupturas %s: %s" % (mkt, str(e)[:40]))
        if "soportes_bot" in mods:
            try:
                for t in mods["soportes_bot"].engine(raw, cost)[0]:
                    add("Soportes", mkt, t["signal_bar"], t, SOPORTES * rb.cross_mult(xr, t["signal_bar"], t["dir"]), t["status"], t["R"], t.get("open_R"), t["exit_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Soportes %s: %s" % (mkt, str(e)[:40]))
        ob = mods.get("ob_bot")
        if ob and mkt not in getattr(ob, "SKIP", set()):
            try:
                for s in ob.setups(raw, cost):
                    if s["status"] in ("abierta", "cerrada"):
                        add("Order Blocks", mkt, s["bos_bar"], s, OB * rb.cross_mult(xr, s["bos_bar"], s["dir"]), s["status"], s["R"], s.get("open_R"), s["exit_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Order Blocks %s: %s" % (mkt, str(e)[:40]))
        mb = mods.get("max52_bot")
        if mb and mkt not in getattr(mb, "SKIP", set()):
            try:
                for t in mb.engine(raw, cost)[0]:
                    add("52 semanas", mkt, t["signal_bar"], t, MAX52 * rb.cross_mult(xr, t["signal_bar"], t["dir"]), t["status"], t["R"], t.get("open_R"), t["exit_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("52 semanas %s: %s" % (mkt, str(e)[:40]))
    # ---------- rebotes (tiene su propia lista de mercados)
    rbt = mods.get("rebotes_bot")
    if rbt:
        try:
            spx = get("^GSPC", rbt.US).close
        except Exception:  # noqa: BLE001
            spx = None
        for mkt, sym, cost, ca, icon, stock in rbt.MARKETS:
            try:
                for t in rbt.engine(get(sym, ca), cost, spx)[0]:
                    add("Rebotes RSI2", mkt, t["signal_bar"], t, REBOTES, t["status"], t["R"], t.get("open_R"), t["exit_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Rebotes %s: %s" % (mkt, str(e)[:40]))
    # ---------- Kevin (impulsos)
    try:
        import impulsos_bot as ib
        for g in ib.KEVIN:
            try:
                kd = ib.kevin_fetch(g)
                last = kd.close.values[-1]
                for s in ib.kevin_setups(kd, g):
                    if s["status"] not in ("abierta", "cerrada"):
                        continue
                    sg = 1 if s["up"] else -1
                    op = (last - s["entry"]) * sg / abs(s["entry"] - s["stop"]) if s["status"] == "abierta" else None
                    add("Kevin (impulsos)", g["name"], s["placed"], s, KEVIN, s["status"], s["R"], op, s["exit"])
            except Exception as e:  # noqa: BLE001
                errors.append("Kevin %s: %s" % (g["name"], str(e)[:40]))
    except Exception as e:  # noqa: BLE001
        errors.append("impulsos_bot no está en el repo (%s)" % str(e)[:40])
    # ---------- criptos 4h (lo que guarda paper_bot.py)
    if os.path.exists("paper_trades.csv"):
        try:
            p = pd.read_csv("paper_trades.csv")
            for _, r in p.iterrows():
                ent = pd.Timestamp(r["entry_bar"])
                ent = ent.tz_localize("UTC") if ent.tzinfo is None else ent
                ex = r.get("exit_bar")
                ex = None if pd.isna(ex) else pd.Timestamp(ex)
                if ex is not None and ex.tzinfo is None:
                    ex = ex.tz_localize("UTC")
                st = r["status"]
                add("Criptos 4h " + str(r["estrategia"]).split()[0], str(r["activo"]).split("/")[0], ent, None,
                    CRYPTO_RISK, st, r["R"] if st == "cerrada" else None, r["R"] if st == "abierta" else None, ex)
        except Exception as e:  # noqa: BLE001
            errors.append("Criptos 4h: %s" % str(e)[:40])
    df = pd.DataFrame(rows)
    if len(df):
        df["eur"] = np.where(df.status == "cerrada", df.R.astype(float) * df.eur_riesgo, np.nan)
        df["flot"] = np.where(df.status == "abierta", df.open_R.astype(float).fillna(0) * df.eur_riesgo, 0.0)
    return df, errors


def summary(df, st, errors):
    now = datetime.now(timezone.utc)
    start = pd.Timestamp(st["start"])
    cl = df[df.status == "cerrada"].sort_values("cierre") if len(df) else df
    ab = df[df.status == "abierta"] if len(df) else df
    total = cl.eur.sum() if len(cl) else 0.0
    bal = START_BALANCE + total
    flot = ab.flot.sum() if len(ab) else 0.0
    prev = st.get("last_balance", START_BALANCE)
    L = ["📒 RESUMEN DIARIO · %s" % (now + pd.Timedelta(hours=1)).strftime("%d/%m/%Y"),
         "Cuenta virtual desde el %s (1.000 € al empezar) · todo simulado" % start.strftime("%d/%m/%Y"), ""]
    L.append("💰 Saldo: %s (%s · %s)" % (eur(bal, False), eur(total), ("%+.1f %%" % (100 * total / START_BALANCE)).replace(".", ",")))
    L.append("📅 Desde el último resumen: %s" % eur(bal - prev))
    L.append("⏳ Con las abiertas (flotante %s): %s" % (eur(flot), eur(bal + flot, False)))
    if len(cl):
        eq = START_BALANCE + cl.eur.cumsum()
        peak = max(START_BALANCE, eq.max())
        dd = (eq - np.maximum.accumulate(np.r_[START_BALANCE, eq.values])[1:]).min()
        L.append("📉 Peor caída: %s · máximo alcanzado %s" % (eur(min(0.0, dd)), eur(peak, False)))
    L += ["", "📂 Abiertas ahora: %d" % len(ab)]
    if len(ab):
        g = ab.groupby("bot").agg(n=("bot", "size"), f=("flot", "sum")).sort_values("n", ascending=False)
        L += ["   • %s: %d (%s)" % (b, r.n, eur(r.f)) for b, r in g.iterrows()]
        L.append("   Riesgo si saltaran todos los stops iniciales: %s" % eur(-ab.eur_riesgo.sum()))
    L += ["", "📊 Cerradas: %d" % len(cl)]
    if len(cl):
        w = cl[cl.eur > 0]
        lo = cl[cl.eur <= 0]
        pf = w.eur.sum() / -lo.eur.sum() if len(lo) and lo.eur.sum() < 0 else np.inf
        L.append("   Acierto: %s · media por operación %s · factor de beneficio %s" % (
            ("%.0f %%" % (100 * len(w) / len(cl))), eur(cl.eur.mean()), "∞" if np.isinf(pf) else num(pf, 2)))
        s = np.sign(cl.eur.values)
        k = 1
        while k < len(s) and s[-k - 1] == s[-1]:
            k += 1
        pl = "s" if k > 1 else ""
        L.append("   Racha actual: %d %s%s seguida%s" % (k, "ganadora" if s[-1] > 0 else "perdedora", pl, pl))
        best, worst = cl.loc[cl.eur.idxmax()], cl.loc[cl.eur.idxmin()]
        L += ["", "💚 Mayor beneficio: %s · %s %s (%s)" % (eur(best.eur), best.bot, best.mercado, best.cierre.strftime("%d/%m")),
              "💔 Mayor pérdida: %s · %s %s (%s)" % (eur(worst.eur), worst.bot, worst.mercado, worst.cierre.strftime("%d/%m"))]
        rk = cl.groupby("bot").agg(n=("eur", "size"), ac=("eur", lambda x: 100 * (x > 0).mean()), e=("eur", "sum")) \
               .sort_values("e", ascending=False)
        medals = ["🥇", "🥈", "🥉"]
        L += ["", "🏆 Ranking de estrategias (€ ganados):"]
        for i, (b, r) in enumerate(rk.iterrows()):
            L.append("%s %s: %s · %d op. · acierto %.0f %%" % (medals[i] if i < 3 else "%d." % (i + 1), b, eur(r.e), r.n, r.ac))
        L += ["", "👍 Mejor estrategia: %s (%s)" % (rk.index[0], eur(rk.e.iloc[0])),
              "👎 Peor estrategia: %s (%s)" % (rk.index[-1], eur(rk.e.iloc[-1]))]
        mk = cl.groupby("mercado").eur.sum().sort_values()
        L.append("🌍 Mejor mercado: %s (%s) · peor: %s (%s)" % (mk.index[-1], eur(mk.iloc[-1]), mk.index[0], eur(mk.iloc[0])))
    else:
        L.append("   Aún no se ha cerrado ninguna operación desde que empezó la cuenta.")
    if len(cl) < 100:
        L += ["", "ℹ️ Con menos de 100 operaciones los resultados aún son sobre todo suerte: hay que darle meses."]
    if errors:
        L += ["", "⚠️ Sin datos hoy: " + "; ".join(errors[:5])]
    return "\n".join(L), bal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("📒 Prueba: el bot del resumen diario y la cuenta virtual funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"start": datetime.now(timezone.utc).isoformat(), "sent": []}
    if first:
        send("📒 Cuenta virtual creada con 1.000 €. Desde hoy sumaré o restaré cada operación que cierren tus bots "
             "(con el riesgo de sus avisos) y te mandaré un resumen cada noche sobre las 23:00.")
    key = "daily|" + datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if key in st["sent"] and not a.forzar:
        print("El resumen de hoy ya se mandó.")
        return
    df, errors = collect(pd.Timestamp(st["start"]))
    text, bal = summary(df, st, errors)
    if send(text):
        st["sent"] = sorted(set(st["sent"]) | {key})[-400:]
        st["last_balance"] = bal
    if len(df):
        df.drop(columns=["open_R"]).to_csv("cuenta_operaciones.csv", index=False)
    json.dump(st, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
