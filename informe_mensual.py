"""
INFORME MENSUAL: tus bots reales (simulados) frente a lo que dice el backtest -> Telegram. Pasa el dia 1 de cada mes.

Lee cuenta_operaciones.csv (la cuenta virtual) y compara, bot por bot, lo que ha pasado con lo esperado en el
backtest 2016-2026 (2020-2026 en cripto 4h): operaciones al mes, R medio y acierto. Avisa solo de lo raro:
  - un bot que no opera cuando deberia (probabilidad de 0 operaciones menor del 5 %): datos o bot roto;
  - un bot que opera mucho mas de lo normal: posible duplicado;
  - un bot cuyo R medio desde el inicio esta muy por debajo de lo normal (z < -2,5 con 20 o mas operaciones).
Las rachas malas normales NO se avisan: estos bots aciertan poco y ganan con pocas operaciones grandes.

Uso:
  python informe_mensual.py            # informe del mes pasado (una vez por mes)
  python informe_mensual.py --forzar   # mandarlo ahora aunque ya se haya mandado
  python informe_mensual.py --test     # mensaje de prueba
"""
import argparse
import json
import math
import os

import pandas as pd

import rupturas_bot as rb

CSV, SALDO, STATE = "cuenta_operaciones.csv", "cuenta_estado.json", "informe_mensual_state.json"
# bot: (operaciones al mes, R medio por operacion, acierto, desviacion del R) en el backtest
ESPERADO = {
    "52 semanas": (1.65, 5.09, 0.32, 24.06),
    "Cripto4h 52s": (3.67, 0.87, 0.34, 4.14),
    "Cripto4h EMA": (7.32, 0.71, 0.23, 6.6),
    "Cripto4h Radge": (1.46, 0.92, 0.47, 3.05),
    "Cripto4h Tortuga": (10.76, 1.27, 0.22, 10.43),
    "Criptos 4h S1": (5.88, 1.04, 0.25, 6.09),
    "Criptos 4h S2": (4.25, 0.43, 0.43, 2.2),
    "Criptos 4h S4": (5.31, 0.34, 0.4, 2.06),
    "Criptos 4h S5": (3.53, 0.49, 0.42, 2.27),
    "Fed → Oro": (0.07, 4.16, 0.33, 9.67),
    "Kevin (impulsos)": (1.01, 0.6, 0.4, 2.26),
    "Mensual 12m": (0.16, 3.35, 0.48, 8.9),
    "Mensual S1": (0.25, 5.15, 0.34, 24.31),
    "Mensual S5": (0.16, 3.39, 0.6, 10.47),
    "Order Blocks": (3.52, 2.83, 0.14, 18.54),
    "Pullback": (3.71, 4.88, 0.12, 37.88),
    "Pullback + RSI 3": (1.27, 6.51, 0.15, 41.03),
    "RSI 3": (1.65, 4.56, 0.12, 35.33),
    "Rebotes RSI2": (9.09, 0.11, 0.7, 0.57),
    "Retesteo": (2.81, 2.99, 0.19, 16.82),
    "Rupturas S1": (4.05, 1.43, 0.24, 8.54),
    "Rupturas S5": (2.15, 0.76, 0.46, 3.94),
    "Semanal 52s": (0.74, 3.67, 0.5, 15.24),
    "Semanal S1": (1.1, 2.69, 0.35, 10.39),
    "Semanal S5": (0.56, 1.14, 0.46, 3.48),
    "Soportes": (6.21, 6.02, 0.12, 61.62),
    "Turtle": (4.21, 5.39, 0.26, 27.77)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    if a.test:
        rb.send("📋 Prueba: el informe mensual funciona.")
        return
    now = pd.Timestamp.now(tz="UTC")
    mes = (now - pd.Timedelta(days=now.day)).strftime("%Y-%m")          # mes pasado
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if state.get("ultimo") == mes and not a.forzar:
        print("ya enviado", mes)
        return
    df = pd.read_csv(CSV)
    for c in ("te", "tx"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    df["eur"] = pd.to_numeric(df["eur"], errors="coerce").fillna(0.0)
    df["R"] = pd.to_numeric(df["R"], errors="coerce")
    inicio = df.te.min()
    meses_vivo = max((now - inicio).days / 30.44, 0.25)
    cer = df[df.status == "cerrada"].copy()
    cm = cer[cer.tx.dt.strftime("%Y-%m") == mes]
    saldo = json.load(open(SALDO)).get("saldo") if os.path.exists(SALDO) else None

    out = ["📋 INFORME DE %s · tus bots frente al backtest" % mes]
    if saldo is not None:
        out.append("Saldo: %.2f € · Resultado del mes: %+.2f € (%d operaciones cerradas)" % (saldo, cm.eur.sum(), len(cm)))
    out.append("Desde el inicio (%s, %.1f meses): %+.2f € en %d operaciones cerradas" % (
        inicio.strftime("%d/%m/%Y"), meses_vivo, cer.eur.sum(), len(cer)))
    raro, lineas = [], []
    for bot, (opm, Rexp, acexp, sd) in sorted(ESPERADO.items()):
        g = df[df.bot == bot]
        gc = cer[cer.bot == bot]
        lam = opm * meses_vivo
        n = len(g)
        if n == 0 and math.exp(-lam) < 0.05:
            raro.append("⚠️ %s no ha abierto ninguna operación (lo normal serían ~%.0f). Revisa sus datos o su workflow." % (bot, lam))
        if n > lam + 3 * math.sqrt(lam) + 3:
            raro.append("⚠️ %s ha abierto %d operaciones (lo normal serían ~%.0f). ¿Operaciones repetidas?" % (bot, n, lam))
        if len(gc) >= 20:
            z = (gc.R.mean() - Rexp) / (sd / math.sqrt(len(gc)))
            if z < -2.5:
                raro.append("⚠️ %s: R medio %+.2f en %d operaciones frente a %+.2f en el backtest (muy por debajo de lo normal)." % (
                    bot, gc.R.mean(), len(gc), Rexp))
        if len(gc):
            lineas.append("· %s: %d ops, %+.2fR de media, acierto %.0f %% (backtest %+.2fR, %.0f %%)" % (
                bot, len(gc), gc.R.mean(), 100 * (gc.R > 0).mean(), Rexp, 100 * acexp))
    out.append("")
    out += raro if raro else ["✅ Nada raro: todo dentro de lo normal del backtest."]
    if lineas:
        out += ["", "Por bot, desde el inicio (cerradas):"] + lineas
    out.append("\nRecuerda: aciertan poco (12-47 %) y ganan con pocas operaciones grandes; las rachas malas son normales.")
    if rb.send("\n".join(out)) or a.forzar:
        state["ultimo"] = mes
        json.dump(state, open(STATE, "w"))


if __name__ == "__main__":
    main()
