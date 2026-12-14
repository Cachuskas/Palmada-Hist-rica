"""
Bot SIMULADO "FED -> ORO" en velas DIARIAS -> Telegram.

Idea (dic. 2026): cuando la Reserva Federal BAJA los tipos de interes, el oro suele subir en los meses siguientes.
Estudio con todas las decisiones de la Fed de 1994-2026: tras una bajada, el oro sube de media +2,3 % en 20 dias
y +7,5 % en 60 dias (78 % de las veces), frente a +2,5 % de un periodo cualquiera de 60 dias.

Regla:
  COMPRA de oro en la apertura siguiente al dia en que la Fed baja los tipos (programada o de urgencia).
  SL inicial: minimo de las 10 ultimas velas. Sin TP: stop dinamico a 8 ATR del mejor cierre (solo a favor),
  maximo 250 velas. Una sola operacion a la vez.
Backtest (oro, 2001-2026): 13 operaciones, 7 ganadoras, media +3,7 R hasta 2010 y +4,2 R desde 2011.
  OJO: casi todo lo ganan dos operaciones (+20 R en 2001-02 y +23 R en 2020); la tipica deja +0,5 R.
  En la cuenta (10 EUR por operacion): ratio ganancia/caida de 10,61/19,24 a 11,14/19,68; el peor arranque de
  cuenta casi igual (-345 -> -348 EUR); la ganancia tipica a 2 anos baja algo (2.625 -> 2.505 EUR).
Riesgo: 10 EUR por operacion.

De donde salen las bajadas: lista historica (abajo) + la serie oficial DFEDTARU (limite superior del objetivo de
tipos de la Fed) de FRED + los comunicados del FOMC de la web de la Fed (para avisar la misma noche de la decision).
Si no responden, se usa lo que haya; la lista guardada siempre cuenta.

Uso:
  python fed_oro_bot.py              # una pasada
  python fed_oro_bot.py --test       # mensaje de prueba a Telegram
  python fed_oro_bot.py --backtest   # resultado con los datos descargados (Yahoo da ~10 anos)
"""
import argparse
import io
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb

RISK = 10.0
SL_BARS, TRAIL_ATR, MAX_BARS = 10, 8.0, 250
MKT, SYM, ICON = "ORO", "GC=F", "🥇"
STATE, TRADES = "fed_oro_state.json", "fed_oro_trades.csv"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU"
num, send, size_line = rb.num, rb.send, rb.size_line

# Dias de decision de la Fed con BAJADA de tipos (programadas y de urgencia), 1995-2025
CUTS = """1995-07-06 1995-12-19 1996-01-31 1998-09-29 1998-10-15 1998-11-17 2001-01-03 2001-01-31 2001-03-20 2001-04-18
2001-05-15 2001-06-27 2001-08-21 2001-09-17 2001-10-02 2001-11-06 2001-12-11 2002-11-06 2003-06-25 2007-09-18
2007-10-31 2007-12-11 2008-01-22 2008-01-30 2008-03-18 2008-04-30 2008-10-08 2008-10-29 2008-12-16 2019-07-31
2019-09-18 2019-10-30 2020-03-03 2020-03-16 2024-09-18 2024-11-07 2024-12-18 2025-09-17 2025-10-29 2025-12-10""".split()


def fred_cuts():
    """Bajadas segun FRED (fecha de la decision = dia habil anterior a la fecha en que entra en vigor)."""
    req = urllib.request.Request(FRED, headers={"User-Agent": rb.UA})
    s = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=60).read()))
    s.columns = ["date", "v"]
    s["v"] = pd.to_numeric(s.v, errors="coerce")
    s = s.dropna()
    s["date"] = pd.to_datetime(s.date)
    dn = s[s.v.diff() < 0].date
    return [(d - pd.offsets.BDay(1)).normalize() for d in dn]


RSS = "https://www.federalreserve.gov/feeds/press_monetary.xml"


def rss_cuts(days=10):
    """Bajadas del mismo dia: comunicados del FOMC de los ultimos dias en la web de la Fed que dicen 'lower the target range'.
    (FRED puede tardar un dia en actualizarse; esto permite avisar la misma noche de la decision.)"""
    import re
    import xml.etree.ElementTree as ET
    req = urllib.request.Request(RSS, headers={"User-Agent": rb.UA})
    root = ET.fromstring(urllib.request.urlopen(req, timeout=60).read())
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").lower()
        if "fomc statement" not in title:
            continue
        when = pd.Timestamp(it.findtext("pubDate")).tz_convert("America/New_York").tz_localize(None).normalize()
        if (pd.Timestamp.now() - when).days > days:
            continue
        link = it.findtext("link")
        html = urllib.request.urlopen(urllib.request.Request(link, headers={"User-Agent": rb.UA}), timeout=60).read()
        txt = re.sub(r"\s+", " ", html.decode("utf-8", "ignore")).lower()
        if "to lower the target range" in txt or "decided to lower the target range" in txt:
            out.append(when)
    return out


def cut_dates(use_fred=True, errors=None):
    out = sorted(pd.Timestamp(x) for x in CUTS)
    if use_fred:
        for name, fn in (("FRED", fred_cuts), ("la web de la Fed", rss_cuts)):
            try:
                for d in fn():
                    if all(abs((d - x).days) > 3 for x in out):
                        out.append(d)
            except Exception as e:  # noqa: BLE001
                if errors is not None:
                    errors.append("%s sin respuesta (%s)" % (name, str(e)[:60]))
    return sorted(out)


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().values


def engine(d, cost, cuts):
    """Devuelve (operaciones, senal_pendiente) con los mismos campos que el bot de 52 semanas."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a = atr(d)
    idx, n = d.index, len(d)
    # Yahoo marca la vela del oro a las 00:00 de Nueva York (04:00-05:00 UTC): la fecha UTC es la de la sesion
    dates = pd.DatetimeIndex((idx.tz_convert("UTC") if idx.tz is not None else idx).date)
    sig = np.zeros(n, bool)
    for cd in cuts:
        k = dates.searchsorted(pd.Timestamp(cd))
        if k < n and (dates[k] - pd.Timestamp(cd)).days <= 5:
            sig[k] = True
    ext = pd.Series(l).rolling(SL_BARS).min().values
    out, i = [], 20
    while i < n:
        if not sig[i] or np.isnan(a[i]) or np.isnan(ext[i]):
            i += 1
            continue
        if i == n - 1:
            return out, dict(dir=1, level=ext[i], stop_ref=ext[i], ref_price=c[i], signal_bar=idx[i], atr=a[i])
        e = i + 1
        entry, stop = o[e], ext[i]
        risk = entry - stop
        if risk < 0.2 * a[i]:
            i += 1
            continue
        init, best, x, Rr, why = stop, entry, None, None, None
        for t in range(e, min(e + MAX_BARS, n)):
            if l[t] <= stop:
                px = min(o[t], stop) if t > e else stop
                Rr, x = (px - entry) / risk, t
                why = "stop dinámico" if stop - init > 1e-9 else "stop inicial"
                break
            best = max(best, c[t])
            stop = max(stop, best - TRAIL_ATR * a[t])
        t_ = dict(signal_bar=idx[i], entry_bar=idx[e], dir=1, level=init, entry=entry, stop=init, cur_stop=stop,
                  risk=risk, atr=a[i], status="abierta", exit_bar=None, R=None, motivo=None,
                  open_R=(c[-1] - entry) / risk)
        if Rr is None and e + MAX_BARS <= n:
            x = e + MAX_BARS - 1
            Rr, why = (c[x] - entry) / risk, "tiempo máximo (%d velas)" % MAX_BARS
        if Rr is not None:
            t_.update(status="cerrada", exit_bar=idx[x], R=Rr - 2 * cost * entry / risk, motivo=why)
            out.append(t_)
            i = x + 1
            continue
        out.append(t_)
        return out, None
    return out, None


def msg_signal(p):
    dist = abs(p["ref_price"] - p["stop_ref"])
    return "\n".join([
        "%s Fed → Oro · %s (simulado)" % (ICON, MKT),
        rb.arriesga(RISK),
        "",
        "Señal: 🟢 COMPRA a mercado en la próxima apertura",
        "La Reserva Federal acaba de BAJAR los tipos de interés.",
        "SL inicial ≈ %s (mínimo de las %d últimas velas; a %s del cierre %s)" % (
            num(p["stop_ref"]), SL_BARS, num(dist), num(p["ref_price"])),
        "Sin TP: stop dinámico a %s (%g ATR) del mejor cierre; o trailing de MT5 a unos %s puntos." % (
            num(TRAIL_ATR * p["atr"]), TRAIL_ATR, num(TRAIL_ATR * p["atr"], 0)),
        size_line(MKT, dist, p["ref_price"], RISK),
        "",
        "Por qué: tras las bajadas de la Fed (1994-2026) el oro subió de media +7,5 % en 60 días (78 % de las veces). "
        "Pocas operaciones (13 en 25 años) y casi todo lo ganan unas pocas muy grandes. Solo en demo.",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🥇 Prueba: el bot Fed → Oro funciona.") else 1)
    errors = []
    cuts = cut_dates(errors=errors)
    close_after = next(m[3] for m in rb.MARKETS if m[0] == MKT)
    cost = next(m[2] for m in rb.MARKETS if m[0] == MKT)
    try:
        d = rb.fetch(SYM, close_after)
    except Exception as e:  # noqa: BLE001
        print("%s: sin datos (%s)" % (MKT, str(e)[:100]))
        return
    trades, pending = engine(d, cost, cuts)
    if a.backtest:
        for t in trades:
            print("%s → %s  %s" % (t["entry_bar"].date(), t["exit_bar"].date() if t["exit_bar"] is not None else "abierta",
                                   ("%+.2f R" % t["R"]) if t["R"] is not None else "va %+.2f R" % t["open_R"]))
        r = np.array([t["R"] for t in trades if t["status"] == "cerrada"])
        print("%d cerradas, media %+.2f R" % (len(r), r.mean() if len(r) else 0), "; ".join(errors))
        return
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent, stops = pd.Timestamp(st["start"]), set(st["sent"]), dict(st.get("stops", {}))
    if first:
        send("🥇 Bot Fed → Oro en marcha (simulado): cuando la Reserva Federal baje los tipos de interés, compra oro en "
             "la apertura siguiente, con stop en el mínimo de 10 días y stop dinámico a 8 ATR; 10 € por operación. "
             "Ahora la Fed está subiendo tipos, así que puede pasar tiempo hasta la primera señal.")
    rows, base = [], MKT + "|"
    cclosed = rb.coord_closed("fed_oro")
    if pending and pending["signal_bar"] + close_after >= start:
        key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
        if key not in sent and rb.ssend(msg_signal(pending), rb.nota_nueva(ICON, MKT, "Fed → Oro", 1, RISK)):
            sent.add(key)
    for t in trades:
        if t["signal_bar"] + close_after < start:
            continue
        kb = base + t["signal_bar"].strftime("%Y-%m-%d")
        if "s|" + kb not in sent:
            p_ = dict(dir=1, level=t["level"], stop_ref=t["stop"], ref_price=t["entry"], signal_bar=t["signal_bar"],
                      atr=t["atr"])
            if rb.ssend(msg_signal(p_), rb.nota_nueva(ICON, MKT, "Fed → Oro", 1, RISK, "ya ha entrado")):
                sent.add("s|" + kb)
        if "e|" + kb not in sent and rb.ssend("%s %s · ✅ Entrada simulada a %s (apertura del %s). SL inicial %s · sin TP "
                                              "(stop dinámico)." % (ICON, MKT, num(t["entry"]),
                                                                    t["entry_bar"].strftime("%d/%m"), num(t["stop"])), None):
            sent.add("e|" + kb)
        if kb in cclosed:
            stops.pop(kb, None)
            continue
        if t["status"] == "abierta":
            prev = stops.get(kb, t["stop"])
            if abs(t["cur_stop"] - prev) > 1e-9 and rb.ssend("🔧 Fed → Oro: mueve el SL del oro a %s (antes %s) · va %s R" % (
                    num(t["cur_stop"]), num(prev), ("%+.1f" % t["open_R"]).replace(".", ",")), None):
                stops[kb] = t["cur_stop"]
            stops.setdefault(kb, t["stop"])
        else:
            stops.pop(kb, None)
            if "c|" + kb not in sent and rb.ssend("%s %s · %s Operación Fed → Oro cerrada por %s: %s R (%s)." % (
                    ICON, MKT, "🎯" if t["R"] > 0 else "🛑", t["motivo"], ("%+.2f" % t["R"]).replace(".", ","),
                    t["exit_bar"].strftime("%d/%m")), rb.nota_cerrada(ICON, MKT, "Fed → Oro", 1, t["R"], RISK, t["motivo"])):
                sent.add("c|" + kb)
            rows.append({"mercado": MKT, "lado": "compra", "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 4),
                         "sl_inicial": round(t["stop"], 4), "cierre": t["exit_bar"].date(), "motivo": t["motivo"],
                         "R": round(t["R"], 3), "riesgo_eur": RISK, "resultado_eur": round(t["R"] * RISK, 2)})
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"], "stops": stops}, open(STATE, "w"))
    if errors:
        print("Avisos:", "; ".join(errors))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
