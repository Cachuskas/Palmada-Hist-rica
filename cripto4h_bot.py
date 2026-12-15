"""
CRIPTO 4H TENDENCIA (simulado) -> Telegram. Tres estrategias de tendencia en velas de 4 horas de BTC, ETH y SOL:
  - Tortuga 4h: rotura de 55 velas con orden stop, hasta 4 unidades, stop a 2 N, salida en la rotura contraria de 20.
  - 52s 4h: cierre por encima del maximo (o por debajo del minimo) de las ultimas 250 velas; stop dinamico a 5 ATR.
  - Radge 4h: cierre por encima de la media de 100 velas + 3 desviaciones (solo compras); stop 2 ATR, dinamico a 3 ATR.
  - EMA 1h en velas de 1 HORA (2.a ronda, dic. 2026): compra cuando la EMA 100 cruza por encima de la EMA 400;
    SOLO COMPRAS. Stop en la EMA 100 de la vela de la señal; se cierra en el cruce contrario.
    Backtest (BTC, ETH, SOL, comisiones 0,11 % por lado): ~32 operaciones/año, +3,49 R (2018-2021) y +4,35 R
    (2022-hoy) por operacion, unos 460 / 810 €/año a 5 €, peor caida -91 / -162 €. Antes (80/280, compras y
    ventas): +1,17 / +0,42 R, 434 / 207 €/año, caida -151 / -234. Entrar al azar con la misma salida da
    +3,43 / -0,51 R: desde 2022 el cruce aporta claramente. En la cuenta apenas cambia (6,26 / 11,56 frente a
    6,42 / 11,62), porque la cripto pesa poco en el total.
Entrada en la siguiente vela. 5 € por operacion (Tortuga: 1,25 € por unidad). Datos de Binance (spot), como el bot
de criptos 4h que ya tienes.

Backtest 2018-hoy (BTC, ETH, SOL, con comisiones de 0,11 % por lado): Tortuga +1,27 R por operacion, Radge +0,92 R,
52s +0,86 R (las tres positivas en 2018-2021 y en 2022-hoy). Con el resto de bots: ratio ganancia/caida de 3,95 a
5,93 (2018-2021) y de 3,98 a 4,33 (2022-hoy), por encima del placebo (operaciones cripto al azar).

Uso:
  python cripto4h_bot.py              # una pasada (cada 4 horas)
  python cripto4h_bot.py --test       # mensaje de prueba
  python cripto4h_bot.py --backtest   # resultados con los datos descargados
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb
import max52_bot as mb
import turtle_bot as tb

STATE = "cripto4h_state.json"
COST = 0.0011
RISK = {"Tortuga": tb.RISK_UNIT, "52s": 5.0, "Radge": 5.0, "EMA": 2.5}
# dic. 2026 (3.a ronda): EMA de 5 a 2,5 €. En la cuenta, ratio 2011-hoy de 18,3 a 19,5 y +140 €/año (se activa menos
# la regla de racha); estable entre x0,4 y x0,6. El peor arranque de cuenta igual.
ASSETS = [("BTC", "BTC/USDT", "🟠"), ("ETH", "ETH/USDT", "🔷"), ("SOL", "SOL/USDT", "🟣")]
DAYS = 500                    # historial de 1h que se descarga en cada pasada (suficiente para 250 velas de 4h)
LOOK_52 = 250
RADGE_N, RADGE_K, RADGE_STOP, RADGE_TRAIL, RADGE_MAX = 100, 3.0, 2.0, 3.0, 120
send = rb.send


EMA_FAST, EMA_SLOW = 100, 400     # dic. 2026, 2.a ronda: antes 80/280 con compras y ventas
EMA_LONG_ONLY = True
H1 = {}                       # velas de 1h por simbolo (para el cruce EMA), las rellena h4()


def h4(symbol, days=DAYS):
    """Velas de 4h de Binance (solo bloques completos). Guarda tambien las de 1h en H1 para el cruce de EMAs."""
    import paper_bot as pb
    start = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).timestamp() * 1000)
    path = pb.update_cache(symbol, start)
    x = pd.read_csv(path)
    x.index = pd.to_datetime(x.timestamp, unit="ms", utc=True)
    x = x[~x.index.duplicated()].sort_index()
    x = x[x.index >= pd.Timestamp(start, unit="ms", tz="UTC")]
    d1 = x[["open", "high", "low", "close", "volume"]]
    d = x.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
                              "timestamp": "count"}).dropna()
    d = d[d.timestamp == 4].drop(columns="timestamp")        # solo bloques de 4 velas de 1h ya cerradas
    H1[symbol] = d1
    return d


RADGE_LOOSE, LOOSE_52 = (3.0, 6.0), (5.0, 10.0)   # dic. 2026: Radge a 6 ATR al ir +3R; 52s a 10 ATR al ir +5R (deja correr las grandes)


def radge(d, cost=COST):
    """Ruptura de Bollinger (100 velas, 3 desviaciones), solo compras, con stop dinamico."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    tr = pd.concat([d.high - d.low, (d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs()], axis=1).max(axis=1)
    a = tr.rolling(14).mean().values
    mid, sd = d.close.rolling(RADGE_N).mean().values, d.close.rolling(RADGE_N).std().values
    sig = c > mid + RADGE_K * sd
    out, i, n = [], 0, len(d)
    while i < n - 1:
        if not sig[i] or np.isnan(a[i]):
            i += 1
            continue
        e = i + 1
        entry = o[e]
        risk = RADGE_STOP * a[i]
        stop = entry - risk
        best, j, ex, why = c[e], e, None, None
        while j < n:
            if l[j] <= stop:
                ex, why = (min(o[j], stop) if j > e else stop), "stop"
                break
            best = max(best, c[j])
            if not np.isnan(a[j]):
                tr_ = RADGE_LOOSE[1] if (RADGE_LOOSE and best - entry >= RADGE_LOOSE[0] * risk) else RADGE_TRAIL
                stop = max(stop, best - tr_ * a[j])
            if j - i >= RADGE_MAX:
                ex, why = c[j], "tiempo máximo"
                break
            j += 1
        t = dict(dir=1, signal_bar=d.index[i], entry_bar=d.index[e], entry=entry, stop=entry - risk, cur_stop=stop)
        if ex is None:
            t.update(status="abierta", exit_bar=None, R=None, open_R=(c[-1] - entry) / risk, motivo=None)
            out.append(t)
            break
        t.update(status="cerrada", exit_bar=d.index[j], R=((ex - entry) - cost * (entry + ex)) / risk, motivo=why)
        out.append(t)
        i = j
    return out


def ema_cross(d, cost=COST):
    """Cruce EMA 100/400 en velas de 1h, solo compras (EMA_LONG_ONLY). Stop en la EMA rapida de la vela de la señal (minimo 0,2 veces
    el movimiento medio por vela); salida en la apertura siguiente al cruce contrario, que abre la operacion opuesta."""
    c = d.close
    f, s_ = c.ewm(span=EMA_FAST, adjust=False).mean(), c.ewm(span=EMA_SLOW, adjust=False).mean()
    up = ((f > s_) & (f.shift() <= s_.shift())).values
    dn = ((f < s_) & (f.shift() >= s_.shift())).values
    o, h, l, cl, F = d.open.values, d.high.values, d.low.values, c.values, f.values
    out, i, n = [], EMA_SLOW + 20, len(d)
    while i < n - 1:
        if not (up[i] or (dn[i] and not EMA_LONG_ONLY)):
            i += 1
            continue
        dr = 1 if up[i] else -1
        e = i + 1
        entry, stop = o[e], F[i]
        mv = np.abs(cl[i] - cl[i - 14:i]).mean()
        risk = dr * (entry - stop)
        if risk < 0.2 * mv:
            stop, risk = entry - dr * 0.2 * mv, 0.2 * mv
        j, ex, why, jx = e, None, None, None
        while j < n:
            if (dr == 1 and l[j] <= stop) or (dr == -1 and h[j] >= stop):
                ex = stop if j == e else (min(o[j], stop) if dr == 1 else max(o[j], stop))
                why, jx = "stop", j
                break
            if (dr == 1 and dn[j]) or (dr == -1 and up[j]):
                if j + 1 >= n:
                    break                      # la salida es en la apertura de la vela que aun no existe
                ex, why, jx = o[j + 1], "cruce contrario", j + 1
                break
            j += 1
        t = dict(dir=dr, signal_bar=d.index[i], entry_bar=d.index[e], entry=entry, stop=stop)
        if ex is None:
            t.update(status="abierta", exit_bar=None, R=None, open_R=dr * (cl[-1] - entry) / risk, motivo=None)
            out.append(t)
            break
        t.update(status="cerrada", exit_bar=d.index[jx], R=(dr * (ex - entry) - cost * (entry + ex)) / risk, motivo=why)
        out.append(t)
        i = j
    return out


def all_trades(d, d1=None):
    """{estrategia: [operaciones]} con un formato común (te, tx, entry, stop, status, R, dir, motivo)."""
    res = {}
    res["Tortuga"] = [dict(te=t["start"], tx=t["exit_bar"], entry=t["units"][0][1], stop=t["stop"], status=t["status"],
                           R=t["R"], open_R=t.get("open_R"), dir=t["dir"], motivo=t.get("motivo"), key=t["start"])
                      for t in tb.engine(d, COST)[0]]
    old = mb.LOOK
    try:
        mb.LOOK = LOOK_52
        res["52s"] = [dict(te=t["entry_bar"], tx=t["exit_bar"], entry=t["entry"], stop=t["stop"], status=t["status"],
                           R=t["R"], open_R=t.get("open_R"), dir=t["dir"], motivo=t.get("motivo"), key=t["signal_bar"])
                      for t in mb.engine(d, COST, loose=LOOSE_52)[0]]
    finally:
        mb.LOOK = old
    res["Radge"] = [dict(te=t["entry_bar"], tx=t["exit_bar"], entry=t["entry"], stop=t["stop"], status=t["status"],
                         R=t["R"], open_R=t.get("open_R"), dir=1, motivo=t["motivo"], key=t["signal_bar"])
                    for t in radge(d)]
    if d1 is not None and len(d1):
        res["EMA"] = [dict(te=t["entry_bar"], tx=t["exit_bar"], entry=t["entry"], stop=t["stop"], status=t["status"],
                           R=t["R"], open_R=t.get("open_R"), dir=t["dir"], motivo=t["motivo"], key=t["signal_bar"])
                      for t in ema_cross(d1)]
    return res


def ema_start():
    """Momento en que se activo el cruce EMA (las operaciones anteriores no cuentan en la cuenta virtual)."""
    try:
        v = json.load(open(STATE)).get("ema_on")
        return pd.Timestamp(v) if v else pd.Timestamp.now(tz="UTC")
    except Exception:  # noqa: BLE001
        return pd.Timestamp.now(tz="UTC")


def trades_for_coordinator(cache=None):
    """Lista (bot, mercado, clave, operacion) para el coordinador y el resumen."""
    out, e0 = [], ema_start()
    for name, sym, icon in ASSETS:
        d = cache.get(sym) if cache is not None and sym in cache else h4(sym)
        if cache is not None:
            cache[sym] = d
        if sym not in H1:
            h4(sym)
        for strat, trs in all_trades(d, H1.get(sym)).items():
            for t in trs:
                if strat == "EMA" and pd.Timestamp(t["te"]) < e0:
                    continue
                out.append(("Cripto4h " + strat, name, "%s|%s|%s" % (name, strat, pd.Timestamp(t["key"]).strftime("%Y-%m-%d %H")), t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🪙 Prueba: el bot Cripto 4h tendencia (Tortuga, 52s, Radge y cruce EMA 1h en BTC, ETH y SOL) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if "ema_on" not in st and not a.backtest:
        send("🪙 Nueva estrategia en el bot Cripto 4h: cruce de EMA 100/400 en velas de 1 hora (BTC, ETH y SOL, "
             "solo compras, 2,5 € por operación). Te aviso de cada operación que entra o se cierra en tu cuenta virtual.")
        st["ema_on"] = datetime.now(timezone.utc).isoformat()
    if "ema_25" not in st and "ema_on" in st and not first and not a.backtest:
        send("🪙 Ajuste (dic. 2026): el cruce de EMA 1h de cripto pasa de 5 € a 2,5 € por operación. Con el resto de "
             "bots la cuenta gana más y con la misma caída.")
    st["ema_25"] = True
    if first and not a.backtest:
        send("🪙 Bot Cripto 4h tendencia en marcha (simulado): Tortuga, máximos de 250 velas y Bollinger de Radge en "
             "velas de 4 horas de BTC, ETH y SOL, 5 € por operación. Te aviso de cada operación que entra o se cierra "
             "en tu cuenta virtual.")
    allR = []
    for name, sym, icon in ASSETS:
        try:
            d = h4(sym, days=3000 if a.backtest else DAYS)
            res = all_trades(d, H1.get(sym))
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (name, str(e)[:100]))
            continue
        for strat, trs in res.items():
            if a.backtest:
                allR += [(strat, t["R"]) for t in trs if t["status"] == "cerrada"]
                continue
            for t in trs:
                if pd.Timestamp(t["te"]) < (pd.Timestamp(st["ema_on"]) if strat == "EMA" and st.get("ema_on") else start):
                    continue
                kb = "%s|%s|%s" % (name, strat, pd.Timestamp(t["key"]).strftime("%Y-%m-%d %H"))
                bot = "Cripto 4h " + strat
                if "e|" + kb not in sent and send(rb.entrada(
                        icon, name, bot, t["dir"], t["entry"], t["te"], t["stop"],
                        "sin objetivo fijo (se cierra cuando las medias se cruzan al revés)" if strat == "EMA" else None,
                        RISK[strat], intradia=True)):
                    sent.add("e|" + kb)
                if t["status"] == "cerrada" and "c|" + kb not in sent and send(
                        rb.nota_cerrada(icon, name, bot, t["dir"], t["R"], RISK[strat], t["motivo"])):
                    sent.add("c|" + kb)
    if a.backtest:
        b = pd.DataFrame(allR, columns=["s", "R"])
        for s_, g in b.groupby("s"):
            print("%-8s %4d operaciones · acierto %2.0f %% · media %+.2f R" % (s_, len(g), 100 * (g.R > 0).mean(), g.R.mean()))
        return
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "ema_on": st.get("ema_on"), "ema_25": True}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
