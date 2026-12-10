#!/usr/bin/env python3
"""
Busqueda con validacion 70/30 sobre uno o VARIOS activos.

Para cada configuracion (estrategia sola o pareja, RR, stop, temporalidad) mide:
  - primer 70% de los datos  -> "seleccion" (aqui se elige)
  - ultimo 30% de los datos  -> "test" (no se mira al elegir)
Los resultados de todos los activos se juntan. Una configuracion solo cuenta como
candidata si es rentable en la seleccion y en al menos el 60% de los activos.

Ejemplos:
  python search.py --csv btc.csv eth.csv sol.csv --tf 60 240
  python search.py --sim 3 --tf 60 240                 # 3 activos inventados (solo para probar)
  python search.py --sim 3 --drift 0.00004 --tf 60     # con tendencia inventada (control positivo)

Temporalidades de entrada (--tf, en minutos) y tendencia que se exige en las superiores:
  5 -> M15+M30 | 15 -> M30+H1 | 30 -> H1+H2 | 60 (H1) -> H4+D1 | 240 (H4) -> D1+2D
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

import backtest as bt

TREND = {5: (15, 30), 15: (30, 60), 30: (60, 120), 60: (240, 1440), 240: (1440, 2880), 1440: (10080, 20160)}
TREND_SET = "01,02,03,04,05,11,12,13,14,18,19"   # estrategias de tendencia/ruptura
RRS = (0.5, 1.0, 1.5, 2.0, 3.0)
ATRS = (1.0, 1.5, 3.0)


def prepare(d, tf):
    d = d.resample(f"{tf}min").agg({"open": "first", "high": "max", "low": "min",
                                    "close": "last", "volume": "sum"}).dropna(subset=["close"])
    tfs = TREND[tf]
    up, down = pd.Series(True, index=d.index), pd.Series(True, index=d.index)
    for t in tfs:
        tr = bt.trend_series(d, f"{t}min", 50, base_min=tf, tol_min=2 * max(tfs))
        up &= tr == 1
        down &= tr == -1
    return d, up, down, max(200, int(1.5 * 50 * max(tfs) / tf))


def combos(sigs, window=3):
    rec = lambda x: x.astype(int).rolling(window, min_periods=1).max().astype(bool)
    out = {}
    for a, b in itertools.combinations(sigs, 2):
        A, B = sigs[a], sigs[b]
        long_ = ((A == 1) & rec(B == 1)) | ((B == 1) & rec(A == 1))
        short_ = ((A == -1) & rec(B == -1)) | ((B == -1) & rec(A == -1))
        out[f"{a[:2]}+{b[:2]}"] = bt.sig(bt.first(long_), bt.first(short_))
    return out


def search_asset(raw, tf, fee, slip, label, only, split_frac=0.7):
    d, up, down, warmup = prepare(raw, tf)
    if len(d) < warmup * 1.8:
        print(f"  AVISO {label} M{tf}: {len(d)} velas y {warmup} se gastan en calentar; faltan datos")
    split = int(len(d) * split_frac)
    sigs = {n: fn(d) for n, fn in bt.STRATEGIES.items() if n[:2] in only}
    sigs.update(combos(sigs))
    max_hold = max(10, 240 // tf) if tf <= 30 else 48
    rows = []
    for name, sg in sigs.items():
        for rr, am in itertools.product(RRS, ATRS):
            res = bt.run_backtest(d, sg, up, down, rr=rr, atr_mult=am, fee=fee, slip=slip,
                                  max_hold=max_hold, warmup=warmup)
            row = dict(asset=label, tf=tf, strat=name, rr=rr, atr=am)
            for tag, rs in (("tr", [r for i, r in res if i < split]), ("te", [r for i, r in res if i >= split])):
                m = bt.metrics(rs)
                row[f"n_{tag}"], row[f"win_{tag}"], row[f"exp_{tag}"] = m["trades"], m["win_pct"], m["exp_R"]
            rows.append(row)
    return pd.DataFrame(rows)


def pooled(df):
    x = df.copy()
    for t in ("tr", "te"):
        x[f"se_{t}"] = x[f"exp_{t}"].fillna(0) * x[f"n_{t}"]
        x[f"sw_{t}"] = x[f"win_{t}"].fillna(0) * x[f"n_{t}"]
        x[f"pos_{t}"] = (x[f"exp_{t}"] > 0).astype(int)
    g = x.groupby(["tf", "strat", "rr", "atr"]).agg(
        n_tr=("n_tr", "sum"), n_te=("n_te", "sum"), se_tr=("se_tr", "sum"), se_te=("se_te", "sum"),
        sw_tr=("sw_tr", "sum"), sw_te=("sw_te", "sum"), pos_tr=("pos_tr", "sum"),
        pos_te=("pos_te", "sum"), activos=("asset", "nunique"))
    for t in ("tr", "te"):
        g[f"exp_{t}"] = g[f"se_{t}"] / g[f"n_{t}"].replace(0, np.nan)
        g[f"win_{t}"] = g[f"sw_{t}"] / g[f"n_{t}"].replace(0, np.nan)
    return g.reset_index()


def report(df, min_trades, top):
    g = pooled(df)
    need = np.ceil(0.6 * g.activos)
    cand = g[(g.n_tr >= min_trades) & (g.exp_tr > 0) & (g.pos_tr >= need)]
    base = g[g.n_te >= 30]
    print(f"\nConfiguraciones probadas: {len(g)}. Candidatas (rentables en la seleccion, >= {min_trades} "
          f"operaciones y en el 60% de los activos): {len(cand)}")
    print(f"Referencia: expectativa media en TEST de todas las configuraciones = {base.exp_te.mean():+.3f} R")
    if cand.empty:
        print("\nNinguna configuracion pasa el filtro de seleccion. Es lo normal si no hay ventaja real.")
        return
    cols = ["tf", "strat", "rr", "atr", "n_tr", "win_tr", "exp_tr", "n_te", "win_te", "exp_te", "pos_te", "activos"]
    t = cand.sort_values("exp_tr", ascending=False).head(top)[cols]
    print(f"\nLas {len(t)} mejores en la seleccion y como les fue en el test (win = % acierto, exp = R por operacion):\n")
    print(t.round(3).to_string(index=False))
    v = cand[cand.n_te >= 30]
    if len(v):
        good = v[(v.exp_te > 0) & (v.win_te >= 50) & (v.pos_te >= np.ceil(0.6 * v.activos))]
        print(f"\nCandidatas con >= 30 operaciones en el test: {len(v)}")
        print(f"  expectativa media: seleccion {v.exp_tr.mean():+.3f} R -> test {v.exp_te.mean():+.3f} R")
        print(f"  siguen rentables en el test: {(v.exp_te > 0).mean() * 100:.0f}%")
        print(f"  rentables en el test, con >= 50% de acierto y en el 60% de los activos: {len(good)}")
        if len(good):
            print(good.sort_values("exp_te", ascending=False).head(top)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", help="uno o varios CSV de velas (un activo por archivo)")
    ap.add_argument("--sim", type=int, default=0, help="N activos inventados en vez de CSV")
    ap.add_argument("--drift", type=float, default=0.0, help="tendencia inventada (0 = aleatorio puro)")
    ap.add_argument("--bars", type=int, default=700_000, help="velas M1 inventadas por activo")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tf", type=int, nargs="+", default=[60], choices=list(TREND))
    ap.add_argument("--only", default="trend", help="trend | all | numeros, ej: 01,11,19")
    ap.add_argument("--fee", type=float, default=0.0004, help="comision por lado")
    ap.add_argument("--slip", type=float, default=0.0001, help="deslizamiento por lado")
    ap.add_argument("--min-trades", type=int, default=100)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default="busqueda.csv")
    a = ap.parse_args()

    only = {x.strip().zfill(2) for x in (TREND_SET if a.only == "trend" else
            ",".join(f"{i:02d}" for i in range(1, 22)) if a.only == "all" else a.only).split(",")}
    if a.csv:
        assets = [(os.path.splitext(os.path.basename(p))[0], bt.load_csv(p)) for p in a.csv]
    elif a.sim:
        assets = [(f"sim{k + 1}", bt.synthetic(a.bars, a.seed + k, a.drift)) for k in range(a.sim)]
    else:
        ap.error("indica --csv archivos o --sim N")

    parts = []
    for label, raw in assets:
        for tf in a.tf:
            print(f"{label} M{tf} ...", flush=True)
            parts.append(search_asset(raw, tf, a.fee, a.slip, label, only))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(a.out, index=False)
    report(df, a.min_trades, a.top)
    print(f"\nTabla completa guardada en {a.out}")
