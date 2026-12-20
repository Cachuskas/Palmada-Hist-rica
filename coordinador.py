"""
COORDINADOR de todos los bots (simulado) -> Telegram. Pasa cada noche despues de los bots diarios.

Mira las posiciones de TODOS los bots a la vez y aplica dos reglas que mejoran la cartera en el backtest:
  C) Si un bot DIARIO abre en contra de una operacion que tienes abierta en el mismo mercado (de cualquier bot,
     tambien criptos 4h o Kevin), te avisa para CERRAR esa operacion en la proxima apertura.
  D) Rebotes RSI(2): si algun bot de tendencia ya esta comprado en ese mercado, el rebote va x1,5 (22,5 €);
     si no, x0,5 (7,5 €).
Backtest 1995-hoy (todos los bots): misma ganancia (+1.089 €/ano frente a +1.080 €) y peor caida -707 € frente
a -817 €. 2020-hoy: ganancia por euro de caida 2,85 frente a 2,50.

Guarda en coordinador_state.json las operaciones cerradas antes de tiempo: los bots diarios dejan de mandarte
avisos de esas operaciones. El resumen diario usa build() para llevar la cuenta virtual con estas reglas.

Uso:
  python coordinador.py          # una pasada
  python coordinador.py --test   # mensaje de prueba
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb

STATE = "coordinador_state.json"
INF = pd.Timestamp("2262-01-01", tz="UTC")
DAY = pd.Timedelta(days=1)
REB_UP, REB_DOWN = 1.5, 0.5
# E) racha mala (dic. 2026): si las ultimas STREAK_N operaciones cerradas de un bot suman perdidas, su siguiente
# operacion va a STREAK_MULT del riesgo. Backtest 1995-hoy: peor caida de -738 € a -405 €, ratio ganancia/caida
# de 2,40 a 3,59 (por encima del placebo en 1995-2010 y en 2011-hoy); gana un 18 % menos.
STREAK_N, STREAK_MULT = 10, 0.25   # dic. 2026: x0,25 (antes x0,5)
# F) racha mala de TODA la cuenta (dic. 2026): si las ultimas ACCT_N operaciones cerradas de la cuenta (todos los bots
# juntos, ya con la regla E) suman perdidas, las siguientes van a ACCT_MULT del riesgo (se suma a la regla E).
# Backtest 1995-hoy: peor caida de -258 € a -162 € (1995-2010) y de -339 € a -218 € (2011-hoy); ratio de 3,87 a 5,18
# y de 4,61 a 5,69. Placebo (las mismas operaciones a mitad, al azar): 3,81 y 4,28. Gana un 16-20 % menos.
ACCT_N, ACCT_MULT = 30, 0.25       # dic. 2026: x0,25 (antes x0,5)
# G) FRENO DE CUENTA (dic. 2026): si la cuenta virtual (desde su inicio) esta mas de FRENO_PCT del capital por debajo de
# su maximo, las operaciones nuevas van a FRENO_MULT del riesgo hasta que vuelva a estar cerca del maximo. Simulando
# 120 cuentas nuevas (una por trimestre desde 1996, 2 años cada una): el peor caso pasa de -1.050 € a -331 € y el 10 %
# peor de -559 € a -208 €, a cambio de ganar un tercio menos. Se suma a las reglas E y F.
CAPITAL, FRENO_PCT, FRENO_MULT = 1000.0, 0.10, 0.25
# H) CRIPTO EN CALMA (dic. 2026): si el ATR (14 días) en % del precio de ese cripto está por debajo de CALM_Q veces su
# mediana del último año (CALM_N días), las operaciones de los BOTS DE CRIPTO 4H van a CALM_MULT del riesgo. Son de
# rupturas y tendencia: tras una compresión, las rupturas salen más limpias (R medio +1,81 en calma frente a +0,57;
# en los bots diarios sobre cripto no hay diferencia y no se aplica). Backtest 2018-hoy (cuenta realista, sin Nikkei):
# ratio ganancia/caída 2011-hoy de 17,31 a 19,02, peor caso -308 -> -304. Pasan 14 de 15 variantes vecinas
# (umbral 0,6-1,0, x1,25 / x1,5 / x2). Solo hay 9 años de cripto: vigilarlo.
CALM_Q, CALM_N, CALM_MULT = 0.8, 250, 1.5
CRYPTO_SYM = {"ETH": "ETH-USD"}
# Con E y A a x0,25 (sistema afinado, 1995-2010 / 2011-hoy): ratio de 4,00 / 8,53 a 6,42 / 11,62, peor caida de
# -243 / -291 € a -130 / -173 €, gana un 15-19 % menos. Estable mirando 10-20 (E) y 30-50 (A) operaciones; x0 es peor.


def family(bot):
    """Los criptos 4h cuentan como un solo bot para la racha."""
    return "Criptos 4h" if str(bot).startswith("Criptos 4h") else bot


def streaks(df):
    """{bot: (en_racha_mala_ahora, suma_€_ultimas_N)} y columna 'streak' (True si la operacion entra en racha mala)."""
    df["streak"] = False
    now = {}
    if not len(df):
        return now
    fam = df.bot.map(family)
    eur = df.R.astype(float) * df.base * df.mult
    for f in fam.unique():
        idx = df.index[fam == f]
        cl = df.loc[idx][df.loc[idx].status == "cerrada"].assign(e=eur[idx]).sort_values("tx")
        txs, cum = cl.tx.values, cl.e.cumsum().values
        def last_sum(t):
            k = np.searchsorted(txs, t, side="right")
            if k < STREAK_N:
                return None
            return cum[k - 1] - (cum[k - 1 - STREAK_N] if k - 1 - STREAK_N >= 0 else 0.0)
        for i in idx:
            v = last_sum(df.at[i, "te"].to_datetime64()) if df.at[i, "te"] is not None else None
            if v is not None and v < 0:
                df.at[i, "streak"] = True
        v = last_sum(np.datetime64("2262-01-01"))
        now[f] = (bool(v is not None and v < 0), None if v is None else float(v))
    return now
def account_brake(df, acct_start):
    """Columna 'freno' (True si la operacion entra con la cuenta mas de FRENO_PCT por debajo de su maximo) y lo aplica a
    'mult' en orden de entrada (cada operacion frenada pesa menos en la cuenta). Devuelve (activo_ahora, caida_€)."""
    df["freno"] = False
    if acct_start is None or not len(df):
        return (False, 0.0)
    lim = FRENO_PCT * CAPITAL
    sel = df[(df.senal >= acct_start) & df.te.notna()].sort_values("te")
    closed = []          # (tx, €)
    for i in sel.index:
        te = df.at[i, "te"]
        eq = sum(e for tx, e in closed if tx <= te)
        pk = 0.0
        run = 0.0
        for tx, e in sorted(c for c in closed if c[0] <= te):
            run += e
            pk = max(pk, run)
        if pk - eq > lim:
            df.at[i, "freno"] = True
            df.at[i, "mult"] = df.at[i, "mult"] * FRENO_MULT
        if df.at[i, "status"] == "cerrada" and df.at[i, "tx"] is not None and not pd.isna(df.at[i, "R"]):
            closed.append((df.at[i, "tx"], float(df.at[i, "R"]) * df.at[i, "base"] * df.at[i, "mult"]))
    run = pk = 0.0
    for tx, e in sorted(closed):
        run += e
        pk = max(pk, run)
    return (bool(pk - run > lim), float(run - pk))


def account_streak(df):
    """Columna 'acct' (True si la operacion entra con la cuenta en racha mala) y (en_racha_ahora, suma_€)."""
    df["acct"] = False
    if not len(df):
        return (False, None)
    eur = df.R.astype(float) * df.base * df.mult
    cl = df[df.status == "cerrada"].assign(e=eur).sort_values("tx")
    txs, cum = cl.tx.values, cl.e.cumsum().values

    def last_sum(t):
        k = np.searchsorted(txs, t, side="right")
        if k < ACCT_N:
            return None
        return cum[k - 1] - (cum[k - 1 - ACCT_N] if k - 1 - ACCT_N >= 0 else 0.0)
    for i in df.index:
        v = last_sum(df.at[i, "te"].to_datetime64()) if df.at[i, "te"] is not None else None
        if v is not None and v < 0:
            df.at[i, "acct"] = True
    v = last_sum(np.datetime64("2262-01-01"))
    return (bool(v is not None and v < 0), None if v is None else float(v))


num, send = rb.num, rb.send
# bots que solo compran en indices y acciones (dic. 2026)
LONG_ONLY_BOTS = {"Rupturas S1", "Rupturas S5", "Soportes", "52 semanas", "Order Blocks",
                  "Semanal S1", "Semanal S5", "Semanal 52s", "Turtle", "Mensual S1", "Mensual S5", "Mensual 12m",
                  "Pullback", "Retesteo", "RSI 3", "Pullback + RSI 3"}
# bots cuyas aperturas pueden mandar cerrar otras operaciones (los diarios, que avisan la víspera)
TRIGGERS = {"Rupturas S1", "Rupturas S5", "Soportes", "52 semanas", "Order Blocks", "Rebotes RSI2", "Kevin (impulsos)",
            "Pullback", "Retesteo", "RSI 3", "Pullback + RSI 3"}
FILEBOT = {"Rupturas S1": "rupturas", "Rupturas S5": "rupturas", "Soportes": "soportes", "52 semanas": "max52",
           "Order Blocks": "ob", "Rebotes RSI2": "rebotes", "Pullback": "pullback", "Retesteo": "pullback", "RSI 3": "pullback", "Pullback + RSI 3": "pullback",
           "Semanal S1": "semanal", "Semanal S5": "semanal", "Semanal 52s": "semanal",
           "Mensual S1": "mensual", "Mensual S5": "mensual", "Mensual 12m": "mensual", "Fed → Oro": "fed_oro",
           "Divergencias": "divergencias"}


def ts(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t


def day(x):
    return ts(x).normalize()


def build(start=None, cache=None, errors=None, acct_start=None):
    """Todas las operaciones de todos los bots (desde 'start' si se da), con las reglas C y D aplicadas.
    Devuelve (DataFrame, eventos_C, precios_apertura)."""
    cache = {} if cache is None else cache
    errors = [] if errors is None else errors

    def get(sym, ca):
        if sym not in cache:
            cache[sym] = rb.fetch(sym, ca)
        return cache[sym]

    T = []
    opens = {}

    def add(bot, mkt, kb, dirn, te, tx, entry, stop, status, R, open_R, base_eur, signal):
        if bot in LONG_ONLY_BOTS and not rb.allowed(mkt, dirn):   # solo compras en indices y acciones
            return
        T.append(dict(bot=bot, mercado=mkt, kb=kb, dir=int(dirn), te=ts(te), tx=ts(tx) if tx is not None else INF,
                      entry=entry, stop=stop, status=status, R=R, open_R=open_R, base=base_eur, senal=ts(signal)))

    mods = {}
    for name in ("soportes_bot", "ob_bot", "max52_bot", "rebotes_bot", "pullback_bot", "divergencias_bot"):
        try:
            mods[name] = __import__(name)
        except Exception as e:  # noqa: BLE001
            if name != "divergencias_bot" or not isinstance(e, ImportError):   # el de divergencias es opcional
                errors.append("%s no está en el repo (%s)" % (name, str(e)[:40]))
    for mkt, sym, cost, ca, icon in rb.MARKETS:
        try:
            raw = get(sym, ca)
        except Exception as e:  # noqa: BLE001
            errors.append("%s: sin datos (%s)" % (mkt, str(e)[:40]))
            continue
        o = raw.open.copy()
        o.index = o.index.normalize()
        opens[mkt] = o[~o.index.duplicated(keep="last")]
        xr = rb.ema_cross_recent(raw)
        try:
            d, res, conf = rb.run(raw, cost)
            xd = rb.ema_cross_recent(d)
            for strat, (trades, pend, _rr, _am) in res.items():
                lab = "Rupturas " + strat[:2]
                for t in trades:
                    c_ = conf.get(t["signal_bar"], 0) == t["dir"]
                    add(lab, mkt, "%s|%s|%s" % (mkt, strat[:2], t["signal_bar"].strftime("%Y-%m-%d")), t["dir"],
                        day(t["entry_bar"]), t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"], t["R"],
                        t.get("open_R"), rb.risk_for(strat, c_, rb.cross_mult(xd, t["signal_bar"], t["dir"])), t["signal_bar"])
                if pend:
                    add(lab, mkt, "%s|%s|%s" % (mkt, strat[:2], pend["signal_bar"].strftime("%Y-%m-%d")), pend["dir"],
                        day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, 0.0, pend["signal_bar"])
        except Exception as e:  # noqa: BLE001
            errors.append("Rupturas %s: %s" % (mkt, str(e)[:40]))
        for modname, lab in (("soportes_bot", "Soportes"), ("max52_bot", "52 semanas")):
            mod = mods.get(modname)
            if not mod or mkt in getattr(mod, "SKIP", set()):
                continue
            try:
                trades, pend = mod.engine(raw, cost, daily=True) if modname == "max52_bot" else mod.engine(raw, cost)
                for t in trades:
                    add(lab, mkt, "%s|%s" % (mkt, t["signal_bar"].strftime("%Y-%m-%d")), t["dir"], day(t["entry_bar"]),
                        t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"], t["R"], t.get("open_R"),
                        mod.RISK * rb.cross_mult(xr, t["signal_bar"], t["dir"]), t["signal_bar"])
                if pend:
                    add(lab, mkt, "%s|%s" % (mkt, pend["signal_bar"].strftime("%Y-%m-%d")), pend["dir"],
                        day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, 0.0, pend["signal_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("%s %s: %s" % (lab, mkt, str(e)[:40]))
        dvm = mods.get("divergencias_bot")   # dic. 2026: divergencias a favor de tendencia (5 €, sin cruce de EMAs)
        if dvm and mkt not in getattr(dvm, "SKIP", set()):
            try:
                trades, pend = dvm.engine(raw, cost)
                for t in trades:
                    add("Divergencias", mkt, "%s|%s" % (mkt, t["signal_bar"].strftime("%Y-%m-%d")), t["dir"],
                        day(t["entry_bar"]), t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"],
                        t["R"], t.get("open_R"), dvm.RISK, t["signal_bar"])
                if pend:
                    add("Divergencias", mkt, "%s|%s" % (mkt, pend["signal_bar"].strftime("%Y-%m-%d")), pend["dir"],
                        day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, 0.0, pend["signal_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Divergencias %s: %s" % (mkt, str(e)[:40]))
        pbm = mods.get("pullback_bot")
        if pbm and mkt not in getattr(pbm, "SKIP", set()):
            for kind in pbm.KINDS:
                try:
                    trades, pend = pbm.engine(raw, cost, kind)
                    for t in trades:
                        add(kind, mkt, "%s|%s|%s" % (mkt, kind, t["signal_bar"].strftime("%Y-%m-%d")), t["dir"],
                            day(t["entry_bar"]), t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"],
                            t["R"], t.get("open_R"), pbm.RISK, t["signal_bar"])
                    if pend:
                        add(kind, mkt, "%s|%s|%s" % (mkt, kind, pend["signal_bar"].strftime("%Y-%m-%d")), pend["dir"],
                            day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, 0.0, pend["signal_bar"])
                except Exception as e:  # noqa: BLE001
                    errors.append("%s %s: %s" % (kind, mkt, str(e)[:40]))
        ob = mods.get("ob_bot")
        if ob and mkt not in getattr(ob, "SKIP", set()):
            try:
                for s in ob.setups(raw, cost):
                    if s["status"] in ("abierta", "cerrada"):
                        add("Order Blocks", mkt, mkt + "|" + s["key"], s["dir"], day(s["fill_bar"]),
                            s["exit_bar"] and day(s["exit_bar"]), s["entry"], s["stop"], s["status"], s["R"], s.get("open_R"),
                            ob.RISK * rb.cross_mult(xr, s["bos_bar"], s["dir"]), s["bos_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Order Blocks %s: %s" % (mkt, str(e)[:40]))
    try:   # Fed -> Oro (dic. 2026): compra oro tras cada bajada de tipos de la Fed
        import fed_oro_bot as fo
        ca_ = next(m[3] for m in rb.MARKETS if m[0] == fo.MKT)
        cost_ = next(m[2] for m in rb.MARKETS if m[0] == fo.MKT)
        trades, pend = fo.engine(get(fo.SYM, ca_), cost_, fo.cut_dates(errors=errors))
        for t in trades:
            add("Fed → Oro", fo.MKT, "%s|%s" % (fo.MKT, t["signal_bar"].strftime("%Y-%m-%d")), 1, day(t["entry_bar"]),
                t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"], t["R"], t.get("open_R"),
                fo.RISK, t["signal_bar"])
        if pend:
            add("Fed → Oro", fo.MKT, "%s|%s" % (fo.MKT, pend["signal_bar"].strftime("%Y-%m-%d")), 1,
                day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, 0.0, pend["signal_bar"])
    except Exception as e:  # noqa: BLE001
        errors.append("Fed → Oro: %s" % str(e)[:60])
    rbt = mods.get("rebotes_bot")
    if rbt:
        try:
            spx = get("^GSPC", rbt.US).close
        except Exception:  # noqa: BLE001
            spx = None
        for mkt, sym, cost, ca, icon, stock in rbt.MARKETS:
            try:
                raw = get(sym, ca)
                if mkt not in opens:
                    o = raw.open.copy()
                    o.index = o.index.normalize()
                    opens[mkt] = o[~o.index.duplicated(keep="last")]
                trades, pend = rbt.engine(raw, cost, spx)
                for t in trades:
                    add("Rebotes RSI2", mkt, "%s|%s" % (mkt, t["signal_bar"].strftime("%Y-%m-%d")), 1, day(t["entry_bar"]),
                        t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"], t["R"], t.get("open_R"),
                        rbt.RISK, t["signal_bar"])
                if pend:
                    add("Rebotes RSI2", mkt, "%s|%s" % (mkt, pend["signal_bar"].strftime("%Y-%m-%d")), 1,
                        day(pend["signal_bar"]) + DAY, None, None, None, "señal", None, None, rbt.RISK, pend["signal_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Rebotes %s: %s" % (mkt, str(e)[:40]))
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
                    add("Kevin (impulsos)", g["name"], g["name"] + "|" + s["key"], sg, day(s["fill"]),
                        s["exit"] and day(s["exit"]), s["entry"], s["stop"], s["status"], s["R"], op, 10.0, s["placed"])
            except Exception as e:  # noqa: BLE001
                errors.append("Kevin %s: %s" % (g["name"], str(e)[:40]))
    except Exception as e:  # noqa: BLE001
        errors.append("impulsos_bot no está en el repo (%s)" % str(e)[:40])
    if os.path.exists("paper_trades.csv"):
        try:
            p = pd.read_csv("paper_trades.csv")
            for _, r in p.iterrows():
                a_ = str(r["activo"]).split("/")[0]
                sg = 1 if str(r.get("lado", "LARGO")).upper().startswith("L") else -1
                ex = r.get("exit_bar")
                ex = None if pd.isna(ex) else ts(ex)
                st_ = r["status"]
                add("Criptos 4h " + str(r["estrategia"]).split()[0], a_,
                    "%s|%s|%s" % (r["estrategia"], r["activo"], r["entry_bar"]), sg, ts(r["entry_bar"]), ex,
                    r.get("entry"), r.get("stop"), st_, r["R"] if st_ == "cerrada" else None,
                    r["R"] if st_ == "abierta" else None, 5.0, ts(r.get("signal_bar", r["entry_bar"])))
        except Exception as e:  # noqa: BLE001
            errors.append("Criptos 4h: %s" % str(e)[:40])
    try:
        import turtle_bot as tt
        for mkt, sym, cost, ca, icon in rb.MARKETS:
            try:
                for t in tt.engine(get(sym, ca), cost, getattr(tt, "LONG_ONLY_ALL", False))[0]:
                    add("Turtle", mkt, "%s|%s" % (mkt, t["start"].strftime("%Y-%m-%d")), t["dir"], day(t["start"]),
                        t["exit_bar"] and day(t["exit_bar"]), t["units"][0][1], t["stop"], t["status"], t["R"],
                        t.get("open_R"), tt.RISK_UNIT, t["start"])
            except Exception as e:  # noqa: BLE001
                errors.append("Turtle %s: %s" % (mkt, str(e)[:40]))
    except Exception:  # noqa: BLE001
        pass
    try:   # bot semanal: puede cerrarse por la regla C (no la dispara) y cuenta como tendencia para los rebotes
        import semanal_bot as sw
        for mkt, sym, cost, ca, icon in rb.MARKETS:
            try:
                for lab, kb, t in sw.trades_for_coordinator(mkt, get(sym, ca), cost):
                    if t["status"] == "señal":
                        add(lab, mkt, kb, t["dir"], day(t["signal_bar"]) + 3 * DAY, None, None, None, "señal", None, None,
                            0.0, t["signal_bar"])
                    else:
                        add(lab, mkt, kb, t["dir"], day(t["entry_bar"]) - 4 * DAY, t["exit_bar"] and day(t["exit_bar"]),
                            t["entry"], t["stop"], t["status"], t["R"], t.get("open_R"), sw.RISK, t["signal_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Semanal %s: %s" % (mkt, str(e)[:40]))
    except Exception as e:  # noqa: BLE001
        errors.append("semanal_bot no está en el repo (%s)" % str(e)[:40])
    try:   # bot mensual: igual que el semanal
        import mensual_bot as mw
        for mkt, sym, cost, ca, icon in rb.MARKETS:
            try:
                for lab, kb, t in mw.trades_for_coordinator(mkt, get(sym, ca), cost):
                    if t["status"] == "señal":
                        add(lab, mkt, kb, t["dir"], day(t["signal_bar"]) + DAY, None, None, None, "señal", None, None,
                            0.0, t["signal_bar"])
                    else:
                        add(lab, mkt, kb, t["dir"], day(t["entry_bar"] - pd.offsets.MonthBegin(1)),
                            t["exit_bar"] and day(t["exit_bar"]), t["entry"], t["stop"], t["status"], t["R"],
                            t.get("open_R"), mw.RISK, t["signal_bar"])
            except Exception as e:  # noqa: BLE001
                errors.append("Mensual %s: %s" % (mkt, str(e)[:40]))
    except Exception as e:  # noqa: BLE001
        errors.append("mensual_bot no está en el repo (%s)" % str(e)[:40])
    try:   # cripto 4h tendencia (Tortuga, 52s y Radge en velas de 4h): solo cuenta en la cuenta virtual y en la racha
        import cripto4h_bot as c4
        for lab, mkt, kb, t in c4.trades_for_coordinator():
            add(lab, mkt, kb, t["dir"], ts(t["te"]), t["tx"] if t["tx"] is not None else None, t["entry"], t["stop"],
                t["status"], t["R"], t.get("open_R"), c4.RISK[lab.split()[-1]], t["te"])
    except Exception as e:  # noqa: BLE001
        errors.append("Cripto 4h tendencia: %s" % str(e)[:60])
    for a_, sym in (("ETH", "ETH-USD"),):
        if a_ not in opens:
            try:
                o = get(sym, pd.Timedelta(hours=24)).open.copy()
                o.index = o.index.normalize()
                opens[a_] = o[~o.index.duplicated(keep="last")]
            except Exception:  # noqa: BLE001
                pass
    df = pd.DataFrame(T)
    if not len(df):
        return df, [], opens
    df["mult"] = 1.0
    df["early"] = None
    df["early_by"] = None
    # D) rebotes: tendencia comprada en ese mercado (cualquier otro bot) en el momento de entrar
    trend = df[(~df.bot.isin(["Rebotes RSI2", "Turtle"])) & (df.dir == 1) & (df.status.isin(["abierta", "cerrada"]))]
    for i in df.index[df.bot == "Rebotes RSI2"]:
        r = df.loc[i]
        q = trend[(trend.mercado == r.mercado) & (trend.te <= r.te) & (trend.tx > r.te)]
        df.at[i, "mult"] = REB_UP if len(q) else REB_DOWN
        df.at[i, "trend_by"] = q.bot.iloc[0] if len(q) else None
    # H) cripto en calma: riesgo x CALM_MULT en los bots de cripto 4h
    df["calma"] = False
    for mkt in df.mercado.unique():
        if mkt not in rb.CRYPTO and mkt not in CRYPTO_SYM:
            continue
        try:
            sym, ca = next(((m[1], m[3]) for m in rb.MARKETS if m[0] == mkt), (CRYPTO_SYM.get(mkt), pd.Timedelta(hours=24)))
            dd = get(sym, ca)
            pc = dd.close.shift()
            tr = pd.concat([dd.high - dd.low, (dd.high - pc).abs(), (dd.low - pc).abs()], axis=1).max(axis=1)
            ap = tr.rolling(14).mean() / dd.close
            rel = (ap / ap.rolling(CALM_N).median())
            rel.index = rel.index.normalize()
            rel = rel[~rel.index.duplicated(keep="last")].dropna()
            idx = df.index[(df.mercado == mkt) & df.te.notna() & df.bot.str.startswith("Cripto")]
            for i in idx:
                prev = rel[rel.index < df.at[i, "te"].normalize()]
                if len(prev) and prev.iloc[-1] < CALM_Q:
                    df.at[i, "calma"] = True
                    df.at[i, "mult"] = df.at[i, "mult"] * CALM_MULT
        except Exception as e:  # noqa: BLE001
            errors.append("Cripto en calma %s: %s" % (mkt, str(e)[:40]))
    # C) cierre si un bot diario abre en contra (incluye señales para mañana)
    trig = df[df.bot.isin(TRIGGERS) & df.status.isin(["abierta", "cerrada", "señal"])]
    events = []
    for i in df.index[df.status.isin(["abierta", "cerrada"]) & (df.bot != "Turtle") & ~df.bot.str.startswith("Cripto4h")]:
        r = df.loc[i]
        q = trig[(trig.mercado == r.mercado) & (trig.dir == -r.dir) & (trig.te > r.te) & (trig.te < r.tx)]
        if not len(q):
            continue
        b = q.sort_values("te").iloc[0]
        px = opens.get(r.mercado, pd.Series(dtype=float)).get(b.te, np.nan)
        df.at[i, "early"] = b.te
        df.at[i, "early_by"] = b.bot
        events.append(dict(i=i, by=b.bot, by_kb=b.kb, when=b.te, px=px))
        if not np.isnan(px) and r.entry is not None and r.stop is not None and abs(r.entry - r.stop) > 0:
            df.at[i, "R"] = (px - r.entry) * r.dir / abs(r.entry - r.stop)
            df.at[i, "status"] = "cerrada"
            df.at[i, "tx"] = b.te
            df.at[i, "open_R"] = None
    df.attrs["streak_now"] = streaks(df)
    df.loc[df.streak, "mult"] = df.loc[df.streak, "mult"] * STREAK_MULT
    df.attrs["acct_now"] = account_streak(df)
    df.loc[df.acct, "mult"] = df.loc[df.acct, "mult"] * ACCT_MULT
    df.attrs["freno_now"] = account_brake(df, acct_start if acct_start is not None else start)
    df["eur_riesgo"] = df.base * df.mult
    if start is not None:
        df = df[df.senal >= start]
    return df, events, opens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🧭 Prueba: el coordinador de bots funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"start": datetime.now(timezone.utc).isoformat(), "sent": [], "closed": {}}
    start = pd.Timestamp(st["start"])
    if first:
        send("🧭 Coordinador en marcha: cada noche miraré las posiciones de todos tus bots. Si un bot diario abre en "
             "contra de algo que tienes abierto, te avisaré para cerrarlo; y te diré el tamaño de cada rebote "
             "(x1,5 si ya hay una tendencia comprada, x0,5 si no).")
    sent, closed = set(st["sent"]), {k: set(v) for k, v in st.get("closed", {}).items()}
    errors = []
    try:
        acct0 = pd.Timestamp(json.load(open("resumen_state.json"))["start"])
    except Exception:  # noqa: BLE001
        acct0 = None
    df, events, opens = build(None, errors=errors, acct_start=acct0)
    msgs = []
    for ev in events:
        r = df.loc[ev["i"]]
        if ev["when"] < start.normalize():
            continue
        key = "c|%s|%s" % (r.bot, r.kb)
        fb = FILEBOT.get(r.bot)
        if fb:
            closed.setdefault(fb, set()).add(r.kb)
        if key in sent:
            continue
        lado = "compra" if r.dir == 1 else "venta"
        nuevo = "venta" if r.dir == 1 else "compra"
        cuando = "en la próxima apertura" if np.isnan(ev["px"]) else "(apertura del %s, a %s)" % (
            ev["when"].strftime("%d/%m"), num(ev["px"]))
        if rb.SIMPLE:
            msgs.append((key, "📒 🔁 Cerrada antes de tiempo en tu cuenta virtual: %s de %s (%s), porque %s ha dado una %s "
                         "en ese mercado." % (lado, r.mercado, r.bot, ev["by"], nuevo)))
        else:
            msgs.append((key, "🔁 CIERRA tu %s de %s en %s %s: el bot %s acaba de dar una %s en ese mercado. "
                         "Entrada %s." % (lado, r.bot, r.mercado, cuando, ev["by"], nuevo,
                                          num(r.entry) if r.entry is not None else "—")))
    for i in df.index[df.bot == "Rebotes RSI2"]:
        r = df.loc[i]
        if r.te < start.normalize() or r.status not in ("señal", "abierta"):
            continue
        key = "d|" + r.kb
        if key in sent:
            continue
        if r.mult > 1:
            txt = "⭐ con tendencia comprada (%s) → riesgo x1,5 = %s €" % (r.get("trend_by"), num(r.eur_riesgo * rb.ESCALA, 1))
        else:
            txt = "sin tendencia comprada en ese mercado → riesgo x0,5 = %s €" % num(r.eur_riesgo * rb.ESCALA, 1)
        if rb.SIMPLE:
            sent.add(key)      # en modo sencillo el tamaño del rebote ya lo aplica la cuenta virtual
            continue
        msgs.append((key, "🔄 Ajuste para el rebote de %s: %s. Calcula el tamaño con ese riesgo." % (r.mercado, txt)))
    racha = st.get("racha", {})
    for f, (bad, v) in sorted(df.attrs.get("streak_now", {}).items()):
        if bool(racha.get(f, False)) == bad:
            continue
        if bad:
            msgs.append(("r|%s|%s" % (f, datetime.now(timezone.utc).date()),
                         "📒 ⚠️ %s está en racha mala (sus últimas %d operaciones suman %s €): sus próximas operaciones "
                         "van a un cuarto del riesgo en tu cuenta virtual hasta que se recupere." % (f.replace("Turtle", "Tortuga"), STREAK_N,
                                                                                         num(v, 0))))
        elif f in racha:
            msgs.append(("r|%s|%s" % (f, datetime.now(timezone.utc).date()),
                         "📒 ✅ %s ha salido de la racha mala: vuelve a su riesgo normal." % f.replace("Turtle", "Tortuga")))
        racha[f] = bool(bad)
    st["racha"] = racha
    bad, v = df.attrs.get("acct_now", (False, None))
    if bool(st.get("racha_cuenta", False)) != bad and ("racha_cuenta" in st or bad):
        if bad:
            msgs.append(("rc|%s" % datetime.now(timezone.utc).date(),
                         "📒 🧯 Tu cuenta virtual está en racha mala (las últimas %d operaciones de todos los bots suman %s €): "
                         "todas las operaciones nuevas van a un cuarto del riesgo hasta que se recupere." % (ACCT_N, num(v, 0))))
        else:
            msgs.append(("rc|%s" % datetime.now(timezone.utc).date(),
                         "📒 ✅ Tu cuenta virtual ha salido de la racha mala: las operaciones vuelven a su riesgo normal."))
    st["racha_cuenta"] = bool(bad)
    fr, dd = df.attrs.get("freno_now", (False, 0.0))
    if bool(st.get("freno", False)) != fr and ("freno" in st or fr):
        if fr:
            msgs.append(("fr|%s" % datetime.now(timezone.utc).date(),
                         "📒 🛑 FRENO DE CUENTA activado: tu cuenta virtual está %s € por debajo de su máximo (más del %d %%). "
                         "Todas las operaciones nuevas van a un cuarto del riesgo hasta que la cuenta se recupere." % (
                             num(-dd, 0), round(FRENO_PCT * 100))))
        else:
            msgs.append(("fr|%s" % datetime.now(timezone.utc).date(),
                         "📒 ✅ Freno de cuenta desactivado: la cuenta se ha recuperado y las operaciones vuelven a su riesgo."))
    st["freno"] = bool(fr)
    # H) operaciones huérfanas (dic. 2026): si una operación abierta desde el inicio de tu cuenta desaparece del todo de
    # los bots (cambio de versión, de datos o de reglas), ningún bot te avisará de cerrarla: se avisa aquí una vez.
    now_open = {}
    for r in df[(df.status == "abierta") & (df.senal >= start)].itertuples():
        now_open[r.kb] = dict(bot=r.bot, mercado=r.mercado, txt="%s · %s %s (entrada %s)" % (
            r.bot, "compra" if r.dir == 1 else "venta", r.mercado, num(r.entry) if r.entry is not None else "?"))
    present = set(df.kb)
    seen = set(zip(df.bot, df.mercado))      # ese bot ha dado datos de ese mercado en esta pasada
    for kb, o in st.get("open_keys", {}).items():
        if not isinstance(o, dict):
            continue
        if kb in present:
            continue
        if (o["bot"], o["mercado"]) not in seen or any(o["mercado"] in e for e in errors):
            now_open[kb] = o                  # fallo de datos: no se avisa, se vuelve a mirar en la próxima pasada
            continue
        if o.get("falta", 0) < 2:             # dic. 2026: Yahoo a veces da una vela diaria a medias (pasó con la plata
            now_open[kb] = dict(o, falta=o.get("falta", 0) + 1)   # el 16/12): solo se avisa si falta 3 pasadas seguidas
            continue
        msgs.append(("h|" + kb, "⚠️ Operación sin seguimiento: %s ya no aparece en ningún bot (ha cambiado la versión o "
                                "los datos). Ningún bot te avisará de cerrarla: si la tienes abierta en la demo, "
                                "ciérrala o gestiónala a mano." % o["txt"]))
    st["open_keys"] = now_open
    for key, m in msgs:
        if send(m):
            sent.add(key)
    st.update(sent=sorted(sent)[-3000:], closed={k: sorted(v)[-500:] for k, v in closed.items()})
    json.dump(st, open(STATE, "w"))
    if errors:
        print("Avisos:", "; ".join(errors[:5]))
    print("Pasada completada: %d avisos." % len(msgs))


if __name__ == "__main__":
    main()
