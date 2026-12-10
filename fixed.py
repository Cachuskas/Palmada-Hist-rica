#!/usr/bin/env python3
"""
Prueba una regla YA ELEGIDA (sin buscar ni reajustar nada) sobre los CSV que le des.
Sirve para comprobar si la idea funciona tambien en otros activos (oro, EUR/USDT...).

  python fixed.py --csv paxg5.csv eur5.csv --fee 0.001
  python fixed.py --csv btc5.csv eth5.csv sol5.csv --fee 0.001        # reproduce lo de cripto

  python fixed.py --csv sp500.csv --tf 1440 --fee 0.0003               # indices en velas DIARIAS

Reglas fijas (H4 con tendencia en D1 y 2D; o diario con tendencia semanal y quincenal; EMA 50):
  A) Ruptura ATR            RR 3:1, stop 3 ATR
  B) Donchian + Ruptura ATR RR 3:1, stop 3 ATR
  C) Keltner + Ruptura ATR  RR 3:1, stop 3 ATR
Muestra la expectativa con costes y SIN costes, por activo, por año, largos/cortos y un
control con entradas aleatorias.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

import backtest as bt
import search as se

warnings.filterwarnings("ignore")
RULES = [("A Ruptura ATR", ["13"], 3.0, 3.0),
         ("B Donchian + Ruptura ATR", ["11", "13"], 3.0, 3.0),
         ("C Keltner + Ruptura ATR", ["12", "13"], 3.0, 3.0)]


def signal(d, keys):
    sg = {n: fn(d) for n, fn in bt.STRATEGIES.items() if n[:2] in keys}
    return list(sg.values())[0] if len(keys) == 1 else list(se.combos(sg).values())[0]


def run(prep, keys, rr, am, fee, slip, hold=48):
    rows = []
    for a, (d, up, down, warmup) in prep.items():
        sg = signal(d, keys)
        for i, x in bt.run_backtest(d, sg, up, down, rr=rr, atr_mult=am, fee=fee, slip=slip,
                                    max_hold=hold, warmup=warmup):
            rows.append(dict(asset=a, t=d.index[i], R=x, side=int(sg.iloc[i])))
    t = pd.DataFrame(rows)
    return t.sort_values("t").reset_index(drop=True) if len(t) else t


def stat(t):
    return "sin operaciones" if len(t) == 0 else f"{t.R.mean():+.2f}R/{len(t)}op/{100 * (t.R > 0).mean():.0f}%"


def control(prep, rr, am, fee, slip, reps=40, p=0.05, hold=48):
    n_real = None
    out = []
    for s in range(reps):
        rng = np.random.default_rng(s)
        rs = []
        for a, (d, up, down, warmup) in prep.items():
            sg = pd.Series(0, index=d.index)
            hit = rng.random(len(d)) < p
            side = rng.choice([1, -1], len(d))
            sg[hit] = side[hit]
            rs += [x for _, x in bt.run_backtest(d, sg, up, down, rr=rr, atr_mult=am, fee=fee,
                                                 slip=slip, max_hold=hold, warmup=warmup)]
        out.append(np.mean(rs) if rs else np.nan)
    return np.array(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--fee", type=float, default=0.001, help="comision por lado (0.001 = 0,1%%)")
    ap.add_argument("--slip", type=float, default=0.0001)
    ap.add_argument("--before", help="usar solo datos anteriores a esta fecha (AAAA-MM-DD), p. ej. para probar en el pasado no visto")
    ap.add_argument("--after", help="usar solo datos desde esta fecha (AAAA-MM-DD)")
    ap.add_argument("--tf", type=int, default=240, choices=[240, 1440],
                    help="240 = H4 (CSV de velas de 1 hora); 1440 = diario (CSV de velas diarias)")
    a = ap.parse_args()
    daily = a.tf == 1440
    hold, p_ctl = (30, 0.03) if daily else (48, 0.05)

    prep = {}
    for p in a.csv:
        name = os.path.splitext(os.path.basename(p))[0]
        d = bt.load_csv(p)
        if a.before:
            d = d[d.index < pd.Timestamp(a.before, tz="UTC")]
        if a.after:
            d = d[d.index >= pd.Timestamp(a.after, tz="UTC")]
        if len(d) < 300:
            print(f"AVISO {name}: solo {len(d)} velas tras filtrar fechas; se omite")
            continue
        step = d.index.to_series().diff().median()
        want = pd.Timedelta(days=1) if daily else pd.Timedelta(hours=1)
        if step != want:
            print(f"AVISO {name}: el paso entre velas es {step}, se esperaban velas de {'1 dia' if daily else '1 hora'}")
        prep[name] = se.prepare(d, a.tf)
        if len(prep[name][0]) < prep[name][3] * 2:
            print(f"AVISO {name}: pocos datos ({len(prep[name][0])} velas); el filtro de tendencia necesita ~{prep[name][3]} solo para calentar")
        h = d.close.resample("1D").last().dropna()
        yrs_ = max((h.index[-1] - h.index[0]).days / 365.25, 0.1)
        bh_dd = ((h.cummax() - h) / h.cummax()).max()
        print(f"{name}: {len(d):,} velas {d.index[0].date()} -> {d.index[-1].date()}  buy&hold {(h.iloc[-1] / h.iloc[0] - 1) * 100:+.0f}% "
              f"({((h.iloc[-1] / h.iloc[0]) ** (1 / yrs_) - 1) * 100:+.1f}%/año, caida maxima {bh_dd * 100:.0f}%)  "
              f"volatilidad media por vela {100 * (se.bt.atr(prep[name][0]) / prep[name][0].close).mean():.2f}%")
    print(f"Comision {a.fee * 100:.2f}% + deslizamiento {a.slip * 100:.2f}% por lado\n")

    for label, keys, rr, am in RULES:
        t = run(prep, keys, rr, am, a.fee, a.slip, hold)
        t0 = run(prep, keys, rr, am, 0.0, 0.0, hold)
        print(f"=============== {label}  (H4, RR {rr:g}:1, stop {am:g} ATR) ===============")
        if len(t) < 30:
            print(f"  Solo {len(t)} operaciones: no es suficiente para sacar conclusiones.\n")
            continue
        t["year"] = t.t.dt.year
        se_ = t.R.std() / np.sqrt(len(t))
        yrs = max((t.t.iloc[-1] - t.t.iloc[0]).days / 365.25, 0.1)
        eq = (1 + 0.01 * t.R.values).cumprod()
        dd = ((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)).max()
        print(f"  CON costes : {stat(t)} | IC95% [{t.R.mean() - 1.96 * se_:+.2f}, {t.R.mean() + 1.96 * se_:+.2f}] R")
        print(f"  SIN costes : {stat(t0)}   -> los costes se llevan {t0.R.mean() - t.R.mean():.2f} R por operacion")
        print("  por activo :", "  ".join(f"{k}: {stat(g)}" for k, g in t.groupby("asset")))
        print("  largos/cortos:", f"LARGOS {stat(t[t.side == 1])}  |  CORTOS {stat(t[t.side == -1])}")
        print("  por año    :", "  ".join(f"{y}: {stat(g)}" for y, g in t.groupby("year")))
        print(f"  1% por operacion: {100 * (eq[-1] ** (1 / yrs) - 1):+.1f}%/año, caida maxima {100 * dd:.1f}%, {len(t) / yrs:.0f} op/año")
        c = control(prep, rr, am, a.fee, a.slip, p=p_ctl, hold=hold)
        diff = t.R.mean() - np.nanmean(c)
        z = diff / se_
        blocks = t.t.dt.tz_localize(None).dt.to_period("M")
        zc = diff / (np.sqrt(((t.R - t.R.mean()).groupby(blocks).sum() ** 2).sum()) / len(t))
        print(f"  Control aleatorio: {np.nanmean(c):+.3f} R (5-95%: {np.nanpercentile(c, 5):+.2f} a {np.nanpercentile(c, 95):+.2f})")
        print(f"  >> Diferencia con el aleatorio: {diff:+.2f} R | z ingenuo {z:.1f} | z CORREGIDO por correlacion entre activos {zc:.1f} "
              f"-> {'distinguible del azar' if zc >= 2 else 'NO distinguible del azar' if zc < 1.5 else 'dudoso'} "
              f"(hace falta >= 2, y mejor >= 3 si has probado varias reglas)\n")
