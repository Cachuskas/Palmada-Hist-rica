#!/usr/bin/env python3
"""
BOT EN MODO SIMULADO (paper trading). NO opera con dinero ni necesita claves API.

Cada 4 horas (al cerrar cada vela H4) descarga las velas publicas de Binance, aplica 5 reglas
de ruptura sobre BTC, ETH y SOL y apunta en un archivo las operaciones que habria hecho.
Usa exactamente el mismo codigo de señales y salidas que el backtest (backtest.py y search.py).

Uso (en la carpeta donde estan backtest.py y search.py):
  pip install pandas numpy ccxt
  python paper_bot.py            # una pasada: actualiza datos, apunta operaciones y muestra el resumen
  python paper_bot.py --loop     # se queda abierto y se actualiza solo en cada cierre de vela H4
  python paper_bot.py --reset    # archiva el periodo actual y empieza uno nuevo

Archivos que crea:
  paper_config.json   fecha de inicio del periodo simulado (no lo borres)
  paper_data/         velas descargadas de Binance
  paper_trades.csv    todas las operaciones (cerradas y abiertas), se reescribe en cada pasada

Horas en UTC (Madrid = UTC+1 en invierno, UTC+2 en verano). Las velas H4 cierran a las
00, 04, 08, 12, 16 y 20 UTC.
"""
import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt
import search as se

# ------------------------------------------------------------------ configuracion
ASSETS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
# nombre, estrategias (numeros de backtest.py), RR, stop en ATR, expectativa del backtest 5 años (R/operacion)
STRATS = [
    ("S1 Ruptura ATR RR3 stop1", ["13"], 3.0, 1.0, 0.15),
    ("S2 Donchian+ATR RR3 stop3", ["11", "13"], 3.0, 3.0, 0.24),
    # S3 (Donchian+ATR RR1.5) quitada en dic. 2026: desde que no hay TP fijo era idéntica a S2 (mismas 451
    # operaciones), así que cada operación de S2 se arriesgaba dos veces.
    ("S4 Ruptura ATR RR3 stop3", ["13"], 3.0, 3.0, 0.20),
    ("S5 Keltner+ATR RR3 stop3", ["12", "13"], 3.0, 3.0, 0.21),
]
FEE, SLIP, HOLD = 0.001, 0.0001, 120       # 0,1% + 0,01% por lado; maximo 120 velas H4 (20 dias) por operacion
TRAIL_ATR = 3.0   # dic. 2026: SIN objetivo fijo; stop dinamico a 3 ATR del mejor cierre (solo se mueve a favor).
                  # Backtest 2018-hoy (BTC/ETH/SOL): S1 de +0,26/+0,20 R a +1,21/+0,54 R (2018-21 / 2022-hoy); en la
                  # cuenta +344 / +166 €/año, ratio 2018-21 de 5,76 a 8,86 y 2022-hoy de 4,33 a 4,16.
RISK, CAPITAL = 0.01, 10_000               # 1% del capital ficticio por operacion
HISTORY_DAYS = 420                         # historia para calentar los filtros de tendencia
DATA_DIR, CONFIG, TRADES = "paper_data", "paper_config.json", "paper_trades.csv"
H = 3_600_000
H4 = 4 * H


def now_ms():
    return int(time.time() * 1000)


# ------------------------------------------------------------------ datos
def _exchange(mode):
    import ccxt
    ex = ccxt.binance({"options": {"fetchMarkets": {"types": ["spot"]}}})  # solo spot: futuros (fapi/dapi) estan bloqueados desde EE. UU.
    if mode == "vision":                           # espejo publico de datos de Binance (sin claves); util si api.binance.com esta bloqueada
        ex.urls["api"]["public"] = "https://data-api.binance.vision/api/v3"
    return ex


def fetch_ohlcv(symbol, since_ms):
    """Descarga velas de 1h. Prueba api.binance.com y, si falla (p. ej. servidores de EE. UU. bloqueados), data-api.binance.vision."""
    modes = [os.environ["PAPER_DATA_HOST"]] if os.environ.get("PAPER_DATA_HOST") else ["default", "vision"]
    last_err = None
    for mode in modes:
        try:
            ex = _exchange(mode)
            rows, now, since = [], now_ms(), since_ms
            while since < now:
                batch = ex.fetch_ohlcv(symbol, "1h", since=since, limit=1000)
                if not batch:
                    break
                rows += batch
                since = batch[-1][0] + H
                time.sleep(ex.rateLimit / 1000)
            return rows
        except Exception as ex_err:               # noqa: BLE001
            last_err = ex_err
            print(f"  (descarga con '{mode}' fallo: {str(ex_err)[:90]})")
    raise last_err


def update_cache(symbol, history_start_ms):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, symbol.replace("/", "_") + "_1h.csv")
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=cols)
    since = int(old.timestamp.max()) + H if len(old) else history_start_ms
    new = pd.DataFrame(fetch_ohlcv(symbol, since), columns=cols)
    df = pd.concat([old, new]).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    df = df[df.timestamp + H <= now_ms()]            # fuera la vela de 1 hora que aun no ha cerrado
    df.to_csv(path, index=False)
    return path


def build_h4(path):
    d = bt.load_csv(path)
    ends = d.index[d.index.hour % 4 == 3]            # ultima vela de 1h de un bloque H4 completo
    d = d.loc[:ends[-1]]
    return se.prepare(d, 240)                        # (velas H4, tendencia alcista, bajista, calentamiento)


def signal(d, keys):
    sg = {n: fn(d) for n, fn in bt.STRATEGIES.items() if n[:2] in keys}
    return list(sg.values())[0] if len(keys) == 1 else list(se.combos(sg).values())[0]


# ------------------------------------------------------------------ motor (misma logica que bt.run_backtest)
LOOSE = (3.0, 4.5)   # dic. 2026: al ir +3R el stop dinamico pasa de 3 a 4,5 ATR


def simulate(d, up, down, sg, rr, am, start_idx, warmup, fee=FEE, slip=SLIP, hold=HOLD, trail=TRAIL_ATR):
    """Devuelve (operaciones, señal_pendiente). Una sola posicion a la vez, como en el backtest.
    Entrada en la apertura de la vela siguiente a la señal. Stop inicial a am ATR; SIN objetivo fijo (rr ya no se usa):
    el stop sigue al mejor cierre a `trail` ATR y solo se mueve a favor. Si abre con hueco por encima del stop,
    se sale a la apertura. Maximo `hold` velas. Operaciones sin cerrar -> status 'abierta'."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a = bt.atr(d, 14).values
    s, lo_ok, sh_ok = sg.values, up.values, down.values
    n, out, busy, pending = len(d), [], -1, None
    first = max(warmup, start_idx)
    for i in np.flatnonzero(s != 0):
        if i < first or i <= busy:
            continue
        dr = int(s[i])
        if (dr == 1 and not lo_ok[i]) or (dr == -1 and not sh_ok[i]):
            continue
        risk = am * a[i]
        if not np.isfinite(risk) or risk <= 0:
            continue
        e = i + 1
        if e >= n:                                    # señal en la ultima vela cerrada: entra en la apertura de la proxima
            pending = dict(signal_bar=d.index[i], dir=dr, ref_price=c[i], stop_dist=risk)
            continue
        entry = o[e]
        stop = init = entry - dr * risk
        cost = 2 * (fee + slip) * entry / risk
        best, k, R = c[e], None, None
        for t in range(e, min(e + hold, n)):
            if (l[t] <= stop) if dr == 1 else (h[t] >= stop):
                xp = (min(o[t], stop) if dr == 1 else max(o[t], stop)) if t > e else stop
                k, R, status = t, dr * (xp - entry) / risk - cost, "cerrada"
                why = "stop dinámico" if (stop - init) * dr > 1e-12 else "stop"
                break
            best = max(best, c[t]) if dr == 1 else min(best, c[t])
            tr_ = LOOSE[1] if (LOOSE and (best - entry) * dr >= LOOSE[0] * risk) else trail
            new = best - dr * tr_ * a[t]
            stop = max(stop, new) if dr == 1 else min(stop, new)
        if k is None:
            if e + hold <= n:                         # tiempo maximo cumplido
                k, xp, why, status = e + hold - 1, c[e + hold - 1], "tiempo", "cerrada"
                R = dr * (xp - entry) / risk - cost
            else:                                     # sigue abierta
                k, xp, why, status = n - 1, c[n - 1], "-", "abierta"
                R = dr * (xp - entry) / risk
        out.append(dict(signal_bar=d.index[i], entry_bar=d.index[e], dir=dr, entry=entry, stop=init, tp=np.nan,
                        cur_stop=stop, exit_bar=d.index[k], exit_price=xp, motivo=why, R=R, status=status,
                        velas=k - e + 1))
        busy = k if status == "cerrada" else n + hold
    return out, pending


# ------------------------------------------------------------------ una pasada completa
def load_config(reset=False):
    if reset and os.path.exists(CONFIG):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for f in (CONFIG, TRADES):
            if os.path.exists(f):
                shutil.move(f, f"{f}.archivado_{stamp}")
        print(f"Periodo anterior archivado (*.archivado_{stamp}).")
    if os.path.exists(CONFIG):
        return json.load(open(CONFIG))
    b = now_ms() // H4 * H4
    day = (now_ms() - HISTORY_DAYS * 86_400_000) // 86_400_000 * 86_400_000    # medianoche UTC (alinea las velas de 2 dias)
    cfg = dict(history_start_ms=int(day), paper_start_ms=int(b))
    json.dump(cfg, open(CONFIG, "w"))
    print(f"Nuevo periodo simulado: empieza en {datetime.fromtimestamp(b / 1000, timezone.utc):%Y-%m-%d %H:%M} UTC.")
    return cfg


def run_once(cfg, quiet=False):
    paper_start = pd.Timestamp(cfg["paper_start_ms"], unit="ms", tz="UTC")
    rows, pend_rows, last_bar = [], [], None
    for sym in ASSETS:
        d, up, down, warmup = build_h4(update_cache(sym, cfg["history_start_ms"]))
        start_idx = int(d.index.searchsorted(paper_start))
        last_bar = d.index[-1]
        sigs = {}
        for name, keys, rr, am, exp in STRATS:
            k = tuple(keys)
            if k not in sigs:
                sigs[k] = signal(d, keys)
            trades, pend = simulate(d, up, down, sigs[k], rr, am, start_idx, warmup)
            for t in trades:
                rows.append(dict(estrategia=name, activo=sym, **t))
            if pend:
                pend_rows.append(dict(estrategia=name, activo=sym, **pend, rr=rr, am=am))
    df = pd.DataFrame(rows)
    if len(df):
        df["lado"] = np.where(df.dir == 1, "LARGO", "CORTO")
        df["riesgo_ficticio_eur"] = CAPITAL * RISK
        df.drop(columns="dir").to_csv(TRADES, index=False)
    elif os.path.exists(TRADES):
        os.remove(TRADES)
    if not quiet:
        summary(df, pend_rows, last_bar, paper_start)
    return df, pend_rows, last_bar


def summary(df, pend, last_bar, paper_start):
    print("\n" + "=" * 78)
    print(f"RESUMEN  | ultima vela H4 cerrada: {last_bar:%Y-%m-%d %H:%M} UTC (abierta a esa hora, cierra 4h despues)")
    print(f"Periodo simulado desde {paper_start:%Y-%m-%d %H:%M} UTC | capital ficticio {CAPITAL:,} EUR por estrategia, riesgo {RISK * 100:.0f}% por operacion")
    print("=" * 78)
    cl = df[df.status == "cerrada"] if len(df) else df
    ab = df[df.status == "abierta"] if len(df) else df
    print(f"{'Estrategia':<30}{'Cerradas':>9}{'Abiertas':>9}{'Exp. R':>9}{'Acierto':>9}{'Capital EUR':>13}{'Backtest':>10}")
    for name, keys, rr, am, exp in STRATS:
        c = cl[cl.estrategia == name] if len(cl) else cl
        o = ab[ab.estrategia == name] if len(ab) else ab
        if len(c):
            eq = CAPITAL * (1 + RISK * c.sort_values("exit_bar").R.values).cumprod()[-1]
            print(f"{name:<30}{len(c):>9}{len(o):>9}{c.R.mean():>+9.2f}{100 * (c.R > 0).mean():>8.0f}%{eq:>13,.0f}{exp:>+10.2f}")
        else:
            print(f"{name:<30}{0:>9}{len(o):>9}{'-':>9}{'-':>9}{CAPITAL:>13,}{exp:>+10.2f}")
    n = len(cl)
    print(f"\nOperaciones cerradas en total: {n}. " + ("Con menos de 30 por estrategia NO se puede concluir nada: "
          "sirve para comprobar que el bot funciona, no que gane." if n < 150 else ""))
    if len(ab):
        print(f"\nPOSICIONES ABIERTAS AHORA ({len(ab)}) | riesgo abierto sumado: {len(ab) * RISK * 100:.0f}% del capital si fueran reales:")
        for _, r in ab.sort_values("entry_bar").iterrows():
            print(f"  {r.estrategia:<28}{r.activo:<10}{'LARGO' if r.dir == 1 else 'CORTO':<6} entrada {r.entry:,.2f} ({r.entry_bar:%d-%m %H:%M} UTC)  "
                  f"stop {r.stop:,.2f}  objetivo {r.tp:,.2f}  ahora {r.R:+.2f} R")
    if pend:
        nxt = last_bar + pd.Timedelta(hours=4)
        print(f"\nSEÑALES NUEVAS: entrarian en la apertura de la vela de las {nxt:%d-%m %H:%M} UTC (se registran en la siguiente pasada):")
        for p in pend:
            print(f"  {p['estrategia']:<28}{p['activo']:<10}{'LARGO' if p['dir'] == 1 else 'CORTO'}  precio de referencia {p['ref_price']:,.2f}")
    elif not len(ab):
        print("\nSin posiciones abiertas ni señales nuevas ahora mismo.")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop", action="store_true", help="quedarse abierto y actualizar en cada cierre de vela H4")
    ap.add_argument("--reset", action="store_true", help="archivar el periodo actual y empezar de cero")
    a = ap.parse_args()
    cfg = load_config(a.reset)
    if not a.loop:
        run_once(cfg)
        return
    print("Modo continuo: deja esta ventana abierta. Ctrl+C para parar.")
    while True:
        try:
            run_once(cfg)
        except Exception as ex:                       # fallo de red, etc.: reintentar mas tarde
            print(f"[{datetime.now():%H:%M}] Error: {ex!r}. Reintento en 5 minutos.")
            time.sleep(300)
            continue
        wake = (now_ms() // H4 + 1) * H4 + 120_000    # 2 minutos despues del siguiente cierre H4
        print(f"Proxima actualizacion: {datetime.fromtimestamp(wake / 1000, timezone.utc):%Y-%m-%d %H:%M} UTC")
        time.sleep(max(60, (wake - now_ms()) / 1000))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
