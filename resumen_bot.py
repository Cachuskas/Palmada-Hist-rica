"""
CUENTA VIRTUAL + RESUMEN DIARIO de todos los bots -> Telegram (sobre las 23:00 de Madrid).

Lleva una cuenta simulada que empieza con 1.000 € el dia que se pone en marcha y le suma o resta el resultado
en euros de cada operacion que cierran los bots, con el mismo riesgo que dicen sus avisos (dic. 2026: en % del saldo; ver cuenta.py):
  Rupturas S1/S5 (2,5 € o 7,5 € con confluencia), Soportes (3,75 €), Order Blocks (2,5 €), 52 semanas (5 €)
  (en S1, Soportes, OB y 52 semanas: x2 con cruce de EMAs 12/26 reciente, x0,8 sin el),
  Rebotes RSI(2) (15 €), Kevin/impulsos (10 €), Pullback, Retesteo, RSI 3 y Pullback + RSI 3 (5 €), Fed → Oro (10 €) y Criptos 4h S1, S2, S4 y S5 (5 €).
Solo cuentan las operaciones cuya senal es posterior al inicio de la cuenta. No opera nada: todo es simulado.
Aplica las reglas del coordinador: cierres cuando un bot diario abre en contra y rebotes x1,5 / x0,5.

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

import cuenta  # dic. 2026: cada bot arriesga un % del saldo (interés compuesto)
import rupturas_bot as rb
import semaforo as sm  # semáforo 0-4 (solo informativo)

START_BALANCE = 1000.0
STATE = "resumen_state.json"
SOPORTES, OB, MAX52, REBOTES, KEVIN = 5.0, 5.0, 5.0, 15.0, 10.0
CRYPTO_RISK = 5.0
num, send = rb.num, rb.send


def eur(x, sign=True):
    s = ("%+.2f" if sign else "%.2f") % x
    return s.replace(".", ",") + " €"


def collect(start):
    """Operaciones de todos los bots desde 'start', con las reglas del coordinador (cierres y tamaño de rebotes)."""
    import coordinador as co
    errors = []
    df, _ev, _op = co.build(start, errors=errors)
    if len(df):
        df = df[df.status.isin(["abierta", "cerrada"])].copy()
        df["cierre"] = df.tx.where(df.status == "cerrada")
        df["eur"] = np.where(df.status == "cerrada", df.R.astype(float) * df.eur_riesgo, np.nan)
        df["flot"] = np.where(df.status == "abierta", df.open_R.astype(float).fillna(0) * df.eur_riesgo, 0.0)
        df, _ = cuenta.compuesto(df, START_BALANCE)   # cada operación arriesga su % del saldo que había al entrar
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
    L.append("📐 Riesgo por operación: un %% fijo del saldo · ahora 0,5 %% = %s (era 5 € con 1.000 €)" % eur(5.0 * bal / START_BALANCE, False))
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
    try:
        cst = json.load(open("coordinador_state.json"))
        malos = [k for k, v in cst.get("racha", {}).items() if v]
        L.append("⚠️ En racha mala (un cuarto del riesgo): %s" % (", ".join(sorted(malos)) if malos else "ninguno"))
        if cst.get("racha_cuenta"):
            L.append("🧯 Toda la cuenta está en racha mala: operaciones nuevas a un cuarto del riesgo")
        if cst.get("freno"):
            L.append("🛑 Freno de cuenta activado (cuenta más de un 10 % por debajo de su máximo): operaciones nuevas a un cuarto del riesgo")
    except Exception:  # noqa: BLE001
        pass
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
        try:   # semáforo: ¿van mejor las operaciones verdes que las rojas?
            pts = np.array([sm.score(int(r.dir), r.te)[0] for r in cl.itertuples()])
            L += ["", "🚦 Semáforo al entrar (cerradas):"]
            for lab, m in [("🟢 3-4 puntos", pts >= 3), ("🟡 1-2 puntos", (pts >= 1) & (pts <= 2)), ("🔴 0 puntos", pts == 0)]:
                x = cl.eur.values[m]
                L.append("   %s: %d op.%s" % (lab, len(x), " · %s · media %s · acierto %.0f %%" % (
                    eur(x.sum()), eur(x.mean()), 100 * (x > 0).mean()) if len(x) else ""))
        except Exception:  # noqa: BLE001
            pass
        try:   # termómetro: ¿van mejor las que entraron con el mercado tranquilo?
            vp = np.array([sm.vol_pct(r.mercado, r.te) for r in cl.itertuples()], dtype=float)
            L += ["", "🌡️ Volatilidad del mercado al entrar (cerradas):"]
            for lab, m in [("🧊 baja", vp < 0.2), ("normal", (vp >= 0.2) & (vp <= 0.8)), ("🔥 alta", vp > 0.8)]:
                x = cl.eur.values[m]
                L.append("   %s: %d op.%s" % (lab, len(x), " · %s · media %s · acierto %.0f %%" % (
                    eur(x.sum()), eur(x.mean()), 100 * (x > 0).mean()) if len(x) else ""))
        except Exception:  # noqa: BLE001
            pass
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
    cuenta.guardar(bal, datetime.now(timezone.utc).date())   # los avisos de mañana usan este saldo
    if len(df):
        df.drop(columns=["open_R"]).to_csv("cuenta_operaciones.csv", index=False)
    json.dump(st, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
