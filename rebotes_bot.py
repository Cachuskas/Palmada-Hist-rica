"""
Bot SIMULADO de REBOTES con RSI(2) en velas DIARIAS (reversion a la media, solo compras) -> Telegram.

Regla (solo largos):
  COMPRA: la vela cierra por encima de su EMA 200 (tendencia alcista) y el RSI de 2 periodos queda por debajo de 15
          (2-3 dias de caida fuerte). Entrada en la apertura siguiente.
  FILTRO: solo si el S&P 500 cerraba el dia anterior por encima de su EMA 50 (no comprar caidas cuando todo el
          mercado esta bajando: en las grandes caidas reduce las perdidas del bot a la mitad).
  SALIDA: cuando una vela cierra por encima de su media de 5 dias -> se cierra en la apertura siguiente.
          Como mucho 10 velas. Stop de seguridad a 2,5 ATR de la entrada (salta pocas veces).

(dic. 2026: antes RSI < 10. Con < 12-15 la cuenta mejora en 1995-2010 y en 2011-hoy (ratio de 5,15 / 5,57 a
5,50 / 5,84), ~50 % mas operaciones y algo menos de R por operacion: sola, de 82/119 a 101/168 €/año.)
Backtest (11 mercados, con costes y filtro): ~65 operaciones/ano, acierta ~7 de cada 10, +0,11 R de media.
Casi no se parece a los bots de tendencia (correlacion mensual +0,07): con 15 € por operacion, la cartera
completa gana mas y su peor caida baja (de -846 € a -708 € en el backtest).
Riesgo: 15 € por operacion (lo que se pierde SOLO si salta el stop de 2,5 ATR).

Uso:
  python rebotes_bot.py              # una pasada
  python rebotes_bot.py --test       # mensaje de prueba a Telegram
  python rebotes_bot.py --backtest   # resultado con los datos descargados
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb
import semaforo as sm  # semáforo 0-4 (solo informativo)

RISK = 15.0
STOP_ATR, MAX_BARS, RSI_MAX = 2.5, 10, 15   # dic. 2026: RSI(2) < 15 (antes 10)
STATE, TRADES = "rebotes_state.json", "rebotes_trades.csv"
US = pd.Timedelta(hours=6, minutes=35)
EU = pd.Timedelta(hours=8, minutes=35)
MARKETS = [  # nombre, simbolo Yahoo, coste por lado, cierre de la vela respecto a su marca de tiempo, icono, es accion
    ("NASDAQ 100", "^NDX", 0.00008, US, "📊", False),
    ("S&P 500", "^GSPC", 0.00008, US, "📊", False),
    ("DOW JONES", "^DJI", 0.00008, US, "📊", False),
    ("RUSSELL 2000", "^RUT", 0.00008, US, "📊", False),
    ("DAX", "^GDAXI", 0.00008, EU, "🇩🇪", False),
    # NIKKEI 225 quitado (dic. 2026): apertura del índice irreal en Yahoo.
    ("APPLE", "AAPL", 0.0005, US, "🍎", True),
    ("AMAZON", "AMZN", 0.0005, US, "📦", True),
    ("NVIDIA", "NVDA", 0.0005, US, "🟩", True),
    ("MICROSOFT", "MSFT", 0.0005, US, "🪟", True),
    ("TESLA", "TSLA", 0.0005, US, "🚗", True),
]
num, send = rb.num, rb.send


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean().values


def rsi(c, n):
    dl = c.diff()
    up = dl.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-dl.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).values


def size_line(stock, dist, price):
    RISK_ = RISK * rb.ESCALA
    if stock:
        q = RISK_ / dist
        return "Tamaño: %s acciones (unos %s $ de posición) para arriesgar %s € si salta el stop" % (
            num(q, 2), num(q * price, 0), num(RISK_, 0))
    return "Tamaño: %s € por punto para arriesgar %s € si salta el stop" % (num(RISK_ / dist, 3), num(RISK_, 0))


def market_ok(d, spx):
    """True en cada vela de d si el S&P 500 cerraba el dia anterior por encima de su EMA 50."""
    if spx is None:
        return np.ones(len(d), bool)
    s = spx.copy()
    s.index = s.index.normalize()
    s = s[~s.index.duplicated(keep="last")]
    ok = (s > s.ewm(span=50, adjust=False).mean()).astype(float).shift(1)
    idx = d.index.normalize()
    return ok.reindex(ok.index.union(idx)).ffill().reindex(idx).fillna(0).values.astype(bool)


def engine(d, cost, spx=None):
    """Devuelve (operaciones, senal_pendiente). spx = cierres del S&P 500 para el filtro de mercado.
    Una operacion abierta puede llevar exit_pending (cerrar en la proxima apertura)."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    allow = market_ok(d, spx)
    a = atr(d)
    ema = d.close.ewm(span=200, adjust=False).mean().values
    sma5 = d.close.rolling(5).mean().values
    r2 = rsi(d.close, 2)
    idx, n, out, i = d.index, len(d), [], 210
    while i < n:
        if not (c[i] > ema[i] and r2[i] < RSI_MAX and allow[i]) or np.isnan(a[i]):
            i += 1
            continue
        if i == n - 1:
            return out, dict(signal_bar=idx[i], ref_price=c[i], stop_ref=c[i] - STOP_ATR * a[i], rsi2=r2[i],
                             sma5=sma5[i], atr=a[i])
        e = i + 1
        entry, risk = o[e], STOP_ATR * a[i]
        stop = entry - risk
        t_ = dict(signal_bar=idx[i], entry_bar=idx[e], entry=entry, stop=stop, risk=risk, rsi2=r2[i],
                  status="abierta", exit_bar=None, R=None, motivo=None, exit_pending=None,
                  open_R=(c[-1] - entry) / risk, sma5_now=sma5[-1])
        x = None
        for t in range(e, min(e + MAX_BARS, n)):
            if l[t] <= stop:
                px = o[t] if o[t] < stop else stop
                x, R, why = t, (px - entry) / risk, "stop de seguridad"
                break
            hit_ma, last = c[t] > sma5[t], t == e + MAX_BARS - 1
            if hit_ma or last:
                why = "cierre sobre la media de 5 días" if hit_ma else "tiempo máximo (10 velas)"
                if t + 1 < n:
                    x, R = t + 1, (o[t + 1] - entry) / risk
                else:
                    t_["exit_pending"] = dict(bar=idx[t], motivo=why, close=c[t])
                break
        if x is None:
            out.append(t_)
            return out, None
        t_.update(status="cerrada", exit_bar=idx[x], exit_price=entry + R * risk,
                  R=R - 2 * cost * entry / risk, motivo=why)
        out.append(t_)
        i = x
    return out, None


def msg_signal(mkt, icon, stock, p):
    dist = p["ref_price"] - p["stop_ref"]
    return sm.with_line("\n".join([
        "%s Rebote RSI(2) · %s (simulado)" % (icon, mkt),
        "Riesgo base %s € (solo si salta el stop); el coordinador te dirá si va x1,5 o x0,5" % num(RISK, 0),
        "",
        "Señal: 🟢 COMPRA a mercado en la próxima apertura",
        "Ha caído fuerte (RSI 2 = %s) dentro de una tendencia alcista (sobre su EMA 200), y el S&P 500 está "
        "sobre su EMA 50 (el mercado no está en pánico)." % num(p["rsi2"], 1),
        "🛑 Stop de seguridad ≈ %s (2,5 ATR; a %s del cierre %s)" % (num(p["stop_ref"]), num(dist), num(p["ref_price"])),
        "🎯 Salida: cuando cierre por encima de su media de 5 días (ahora %s) te aviso para cerrar en la "
        "siguiente apertura. Como mucho 10 días." % num(p["sma5"]),
        size_line(stock, dist, p["ref_price"]),
        "",
        "Por qué: tras caídas fuertes en tendencia alcista suele rebotar. Acierta ~7 de cada 10 pero gana poco "
        "en cada una. Solo en demo.",
    ]), 1, mkt=mkt)


def _ent(full):
    return rb.ssend(full, None)


def _clo(t, mkt, icon, risk, full):
    return rb.ssend(full, rb.nota_cerrada(icon, mkt, "Rebotes RSI2", 1, t["R"], risk, t.get("motivo")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--csv", nargs="+", help="solo para pruebas: archivos diarios en el orden de MARKETS")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("🔄 Prueba: el bot de rebotes RSI(2) (11 mercados) funciona.") else 1)
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"sent": [], "start": datetime.now(timezone.utc).isoformat()}
    start, sent = pd.Timestamp(st["start"]), set(st["sent"])
    if first and not a.backtest:
        send("🔄 Bot de rebotes RSI(2) en marcha (simulado): compras tras caídas fuertes en tendencia alcista, en "
             "índices y acciones, con velas diarias y 15 € de riesgo por operación. Te avisaré de cada señal, de "
             "cuándo cerrar y del resultado.")
    rows, allR = [], []
    cclosed = rb.coord_closed("rebotes")
    try:
        spx = (rb.from_csv(a.csv[1]) if a.csv else rb.fetch("^GSPC", US)).close
    except Exception as e:  # noqa: BLE001
        print("S&P 500 sin datos (%s): hoy no se dan señales nuevas" % str(e)[:80])
        spx = pd.Series(dtype=float)
    for k, (mkt, sym, cost, close_after, icon, stock) in enumerate(MARKETS):
        try:
            d = rb.from_csv(a.csv[k]) if a.csv else rb.fetch(sym, close_after)
            trades, pending = engine(d, cost, spx)
        except Exception as e:  # noqa: BLE001
            print("%s: sin datos (%s)" % (mkt, str(e)[:100]))
            continue
        if a.backtest:
            r = np.array([t["R"] for t in trades if t["status"] == "cerrada"])
            hh = len(r) // 2
            print("%-13s %4d operaciones, acierto %2.0f %%, media %+.2f R (mitades %+.2f / %+.2f)" % (
                mkt, len(r), (r > 0).mean() * 100, r.mean(), r[:hh].mean(), r[hh:].mean()))
            allR += [(t["entry_bar"], t["R"]) for t in trades if t["status"] == "cerrada"]
            continue
        base = mkt + "|"
        if pending and pending["signal_bar"] + close_after >= start:
            key = "s|" + base + pending["signal_bar"].strftime("%Y-%m-%d")
            if key not in sent and rb.ssend(msg_signal(mkt, icon, stock, pending), rb.nota_nueva(icon, mkt, "Rebotes RSI2", 1, None, "entra en la próxima apertura (el tamaño te lo dice el resumen)")):
                sent.add(key)
        for t in trades:
            if t["signal_bar"] + close_after < start:
                continue
            kb = base + t["signal_bar"].strftime("%Y-%m-%d")
            if "s|" + kb not in sent:
                p_ = dict(signal_bar=t["signal_bar"], ref_price=t["entry"], stop_ref=t["stop"], rsi2=t["rsi2"],
                          sma5=t["sma5_now"])
                if rb.ssend(msg_signal(mkt, icon, stock, p_), rb.nota_nueva(icon, mkt, "Rebotes RSI2", 1, None, "ya ha entrado")):
                    sent.add("s|" + kb)
            if "e|" + kb not in sent and rb.send(rb.entrada(icon, mkt, "Rebotes RSI2", 1, t["entry"], t["entry_bar"], t["stop"],
                                                            "sin objetivo fijo: se cierra cuando cierre por encima de su media "
                                                            "de 5 días (como mucho 10 velas)",
                                                            extra="💶 El tamaño te lo dice el resumen diario")):
                sent.add("e|" + kb)
            if kb in cclosed:          # el coordinador ya te mandó cerrarla
                continue
            xp = t["exit_pending"]
            if t["status"] == "abierta" and xp and "x|" + kb not in sent:
                if _ent("%s %s · 🔔 CIERRA el rebote en la próxima apertura (%s: %s). Va %s R ≈ %s €." % (
                        icon, mkt, xp["motivo"], num(xp["close"]), ("%+.1f" % t["open_R"]).replace(".", ","),
                        num(t["open_R"] * RISK, 0))):
                    sent.add("x|" + kb)
            if t["status"] == "cerrada":
                if "c|" + kb not in sent and _clo(t, mkt, icon, None, "%s %s · 🔄 %s Rebote cerrado (%s) a %s: %s R ≈ %s € (%s)." % (
                        icon, mkt, "🎯" if t["R"] > 0 else "🛑", t["motivo"], num(t["exit_price"]),
                        ("%+.2f" % t["R"]).replace(".", ","), num(t["R"] * RISK, 1),
                        t["exit_bar"].strftime("%d/%m"))):
                    sent.add("c|" + kb)
                rows.append({"mercado": mkt, "senal": t["signal_bar"].date(), "entrada": round(t["entry"], 4),
                             "stop": round(t["stop"], 4), "salida": round(t["exit_price"], 4),
                             "cierre": t["exit_bar"].date(), "motivo": t["motivo"], "R": round(t["R"], 3),
                             "riesgo_eur": RISK, "resultado_eur": round(t["R"] * RISK, 2)})
    if a.backtest:
        b = pd.DataFrame(allR, columns=["t", "R"])
        for lab, x in [("todo el historico", b), ("2020-hoy", b[b.t >= pd.Timestamp("2020-01-01", tz="UTC")])]:
            print("%s: %d operaciones, acierto %.0f %%, media %+.3f R, total %+.0f € con %g € por operacion" % (
                lab, len(x), (x.R > 0).mean() * 100, x.R.mean(), x.R.sum() * RISK, RISK))
        return
    if rows:
        pd.DataFrame(rows).to_csv(TRADES, index=False)
    json.dump({"sent": sorted(sent)[-3000:], "start": st["start"]}, open(STATE, "w"))
    print("Pasada completada.")


if __name__ == "__main__":
    main()
