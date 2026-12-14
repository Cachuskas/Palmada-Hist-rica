"""
CUENTA QUE SE ADAPTA (dic. 2026): cada bot arriesga un % fijo del saldo de tu cuenta, no unos euros fijos.

Los riesgos de los bots están escritos en euros para una cuenta de 1.000 € (5 € = 0,5 %, 7,5 € = 0,75 %,
10 € = 1 %, 15 € = 1,5 %, 2,5 € = 0,25 %, 1,25 € = 0,125 %). Cada operación arriesga ese % del saldo que tenía
la cuenta virtual cuando entró: si la cuenta sube, las operaciones crecen; si baja, se hacen más pequeñas.

- El resumen diario calcula el saldo así (interés compuesto) y guarda el crecimiento en cuenta_estado.json
  ({"saldo": 1100.0, "factor": 1.1, ...}; factor = saldo / 1.000).
- Los avisos de los bots multiplican sus euros por ese factor (y por capital/1.000 si en cuenta.json pones
  otro capital, p. ej. {"capital": 5000} para una cuenta real de 5.000 €).
- Las reglas de racha, racha de cuenta y freno siguen igual (miden en la cuenta de 1.000 € sin compuesto).

Backtest con las operaciones de todos los bots (2011-hoy): con 5 € fijos sobre 5.000 € la cuenta crecía un
17 %/año compuesto (peor caída -11 %); con el % fijo de cada bot sobre 1.000 € (lo de este archivo), un 119 %/año
pero con caídas de hasta -42 % y algún año de -28 %. Solo simulado: no es asesoramiento financiero.
"""
import heapq
import json

import numpy as np
import pandas as pd

BASE = 1000.0
ESTADO = "cuenta_estado.json"


def capital():
    """Capital de cuenta.json (por defecto 1.000 €)."""
    try:
        return max(float(json.load(open("cuenta.json"))["capital"]), 1.0)
    except Exception:  # noqa: BLE001
        return BASE


def crecimiento():
    """Saldo de la cuenta virtual / 1.000 (lo guarda el resumen diario). 1,0 si aún no hay datos."""
    try:
        f = float(json.load(open(ESTADO))["factor"])
        return min(max(f, 0.05), 1000.0) if np.isfinite(f) else 1.0
    except Exception:  # noqa: BLE001
        return 1.0


def escala():
    """Multiplicador de los euros de los avisos: capital/1.000 x crecimiento de la cuenta."""
    return max(capital() / BASE, 0.01) * crecimiento()


def compuesto(df, saldo0=BASE):
    """df con status ('abierta'/'cerrada'), te, tx, R, open_R y eur_riesgo (euros en una cuenta de 1.000 €).
    Devuelve una copia con 'f' (saldo al entrar / 1.000), eur_riesgo, eur y flot ya en euros de la cuenta
    compuesta, y el saldo final (solo con las cerradas)."""
    df = df.copy()
    if not len(df):
        df["f"] = []
        return df, saldo0
    order = df.sort_values("te", kind="mergesort").index
    saldo, pend, f = saldo0, [], {}
    for i in order:
        r = df.loc[i]
        while pend and pend[0][0] <= r.te:
            saldo += heapq.heappop(pend)[2]
        f[i] = saldo / BASE
        if r.status == "cerrada" and pd.notna(r.R):
            heapq.heappush(pend, (r.tx, i, float(r.R) * float(r.eur_riesgo) * f[i]))
    while pend:
        saldo += heapq.heappop(pend)[2]
    df["f"] = pd.Series(f)
    df["eur_riesgo"] = df.eur_riesgo * df.f
    df["eur"] = np.where(df.status == "cerrada", df.R.astype(float) * df.eur_riesgo, np.nan)
    df["flot"] = np.where(df.status == "abierta", df.open_R.astype(float).fillna(0) * df.eur_riesgo, 0.0)
    return df, saldo


def guardar(saldo, cuando):
    json.dump({"saldo": round(float(saldo), 2), "factor": round(float(saldo) / BASE, 6), "fecha": str(cuando)},
              open(ESTADO, "w"))
