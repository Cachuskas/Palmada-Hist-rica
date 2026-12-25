"""
CONECTOR CON ALPACA (cuenta de práctica, dic. 2026)

Copia en la cuenta Paper de Alpaca las operaciones de tus bots, para ver cómo irían con precios y ejecuciones reales.
NUNCA toca dinero real: solo habla con https://paper-api.alpaca.markets (la cuenta de práctica).

Cómo funciona (cada hora):
  1. Pide al coordinador todas las operaciones de los bots (las mismas que la cuenta virtual).
  2. Operación NUEVA abierta (desde que arrancó el conector)  ->  la abre en Alpaca:
       - mercado equivalente: índices -> ETF (NASDAQ 100 = QQQ, S&P 500 = SPY...), metales -> GLD/SLV/CPER,
         acciones -> la acción, cripto -> BTC/USD, ETH/USD, SOL/USD (cripto solo compras: Alpaca no deja vender en corto).
       - mismo % de riesgo que en tu cuenta virtual (5 € de 1.000 € = 0,5 % del saldo de Alpaca).
       - mismo stop en %: si el bot pone el SL a un 2 % del precio, en el ETF también va a un 2 %.
       - deja puesta una orden stop en Alpaca (acciones y ETF), por si el precio llega al SL entre dos pasadas.
  3. Operación que el bot CIERRA (stop dinámico, salida...)  ->  la cierra en Alpaca a mercado.

Modos (variable ALPACA_MODO en el workflow):
  prueba -> se conecta, comprueba la cuenta y los mercados y te dice por Telegram qué haría, SIN mandar órdenes.
  demo   -> manda las órdenes a la cuenta de práctica.

Claves: secretos ALPACA_KEY y ALPACA_SECRET del repositorio (nunca en el código ni en el chat).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import rupturas_bot as rb

BASE = "https://paper-api.alpaca.markets"     # SOLO la cuenta de práctica
DATA = "https://data.alpaca.markets"
STATE = "alpaca_state.json"
MODO = os.environ.get("ALPACA_MODO", "prueba").strip().lower()
CUENTA_VIRTUAL = 1000.0                        # los riesgos de los bots están en € de una cuenta de 1.000 €

SYMBOL = {"NASDAQ 100": "QQQ", "S&P 500": "SPY", "DOW JONES": "DIA", "RUSSELL 2000": "IWM",
          "ORO": "GLD", "PLATA": "SLV", "COBRE": "CPER",
          "DAX": "EWG", "NIKKEI 225": "EWJ", "IBEX 35": "EWP",
          "APPLE": "AAPL", "AMAZON": "AMZN", "NVIDIA": "NVDA", "MICROSOFT": "MSFT", "TESLA": "TSLA",
          "BTC": "BTC/USD", "ETH": "ETH/USD", "SOL": "SOL/USD", "XRP": "XRP/USD"}
MAX_AGE_H = 72          # no se abre una operación del bot que entró hace más de 3 días (llegaríamos muy tarde)
MISS_RUNS = 3           # una operación que desaparece del coordinador se cierra tras 3 pasadas seguidas


def _req(method, url, body=None):
    key, sec = os.environ.get("ALPACA_KEY", ""), os.environ.get("ALPACA_SECRET", "")
    if not key or not sec:
        raise RuntimeError("faltan los secretos ALPACA_KEY / ALPACA_SECRET")
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method,
                               headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec,
                                        "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            txt = resp.read().decode()
            return json.loads(txt) if txt else {}
    except urllib.error.HTTPError as ex:
        raise RuntimeError("Alpaca %s %s -> %s %s" % (method, url.split(".markets")[-1], ex.code,
                                                       ex.read().decode()[:200]))


def api(method, path, body=None):
    return _req(method, BASE + path, body)


def is_crypto(sym):
    return "/" in sym


def last_price(sym):
    if is_crypto(sym):
        q = _req("GET", DATA + "/v1beta3/crypto/us/latest/trades?symbols=" + urllib.parse.quote(sym))
        return float(q["trades"][sym]["p"])
    q = _req("GET", DATA + "/v2/stocks/%s/trades/latest?feed=iex" % sym)
    return float(q["trade"]["p"])


def asset(sym, cache={}):
    if sym not in cache:
        try:
            cache[sym] = api("GET", "/v2/assets/" + urllib.parse.quote(sym, safe=""))
        except Exception as ex:  # noqa: BLE001
            cache[sym] = {"tradable": False, "error": str(ex)[:80]}
    return cache[sym]


def market_name(m):
    return str(m).split("/")[0].replace("USDT", "").strip()


def nf(x, d=2):
    return ("{:,.%df}" % d).format(x).replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    first = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first else {"start": datetime.now(timezone.utc).isoformat(), "lots": {},
                                                    "closed": [], "miss": {}, "skipped": []}
    start = pd.Timestamp(st["start"])
    msgs, problems = [], []

    acct = api("GET", "/v2/account")
    equity = float(acct["equity"])
    clock = api("GET", "/v2/clock")
    stocks_open = bool(clock.get("is_open"))
    positions = {p["symbol"]: p for p in api("GET", "/v2/positions")}

    errors = []
    import coordinador as co
    df, _, _ = co.build(None, errors=errors)
    df = df.copy()
    df["mkt"] = df.mercado.map(market_name)
    now = pd.Timestamp.now(tz="UTC")

    lots = st["lots"]
    # 1) cierres: el bot ha cerrado la operación (o ha desaparecido varias pasadas seguidas)
    by_kb = {r.kb: r for r in df.itertuples()}
    for kb, lot in list(lots.items()):
        r = by_kb.get(kb)
        if r is not None and r.status == "abierta":
            st["miss"].pop(kb, None)
            continue
        if r is None:
            st["miss"][kb] = st["miss"].get(kb, 0) + 1
            if st["miss"][kb] < MISS_RUNS:
                continue
        sym = lot["symbol"]
        if not is_crypto(sym) and not stocks_open:
            continue                     # se cierra en cuanto abra la bolsa
        why = "el bot la ha cerrado (%s R)" % ("%+.2f" % r.R).replace(".", ",") if r is not None and r.R is not None else "el bot ya no la tiene"
        if MODO == "demo":
            try:
                if lot.get("stop_id"):
                    o = api("GET", "/v2/orders/" + lot["stop_id"])
                    if o.get("status") == "filled":
                        why = "saltó el stop en Alpaca a %s" % nf(float(o["filled_avg_price"]))
                        lot["qty"] = 0
                    else:
                        try:
                            api("DELETE", "/v2/orders/" + lot["stop_id"])
                        except Exception:  # noqa: BLE001
                            pass
                qty_close = float(lot["qty"])
                if qty_close > 0 and is_crypto(sym):
                    # Alpaca cobra la comisión de la cripto en la propia moneda: hay algo menos de lo que se compró.
                    # Se vende lo que de verdad hay (todo, si no queda otra operación abierta en esa moneda).
                    pos = positions.get(sym.replace("/", "")) or positions.get(sym) or {}
                    avail = float(pos.get("qty", 0) or 0)
                    otras = any(l2["symbol"] == sym for k2, l2 in lots.items() if k2 != kb)
                    qty_close = min(qty_close, avail) if otras else avail
                    qty_close = float("%.9f" % qty_close)
                    if pos:
                        pos["qty"] = str(max(avail - qty_close, 0))
                    if qty_close <= 0:
                        why += " (en Alpaca ya no quedaba posición)"
                lot["qty"] = qty_close
                if float(lot["qty"]) > 0:
                    api("POST", "/v2/orders", {"symbol": sym, "qty": str(lot["qty"]),
                                               "side": "sell" if lot["dir"] == 1 else "buy", "type": "market",
                                               "time_in_force": "gtc" if is_crypto(sym) else "day"})
            except Exception as ex:  # noqa: BLE001
                problems.append("no pude cerrar %s: %s" % (sym, str(ex)[:120]))
                continue
        px = last_price(sym)
        pnl = (px - lot["price"]) * float(lot["qty"]) * lot["dir"]
        msgs.append("🔒 %sAlpaca · cierro %s %s (%s): %s. Resultado ≈ %s $" % (
            "" if MODO == "demo" else "[prueba] ", "compra" if lot["dir"] == 1 else "venta", sym, lot["bot"], why,
            nf(pnl)))
        st["closed"].append(dict(lot, kb=kb, close=px, pnl=round(pnl, 2), when=now.isoformat()))
        lots.pop(kb)
        st["miss"].pop(kb, None)

    # 2) aperturas: operaciones abiertas que el bot ha empezado desde que arrancó el conector
    sides = {}
    for lot in lots.values():
        sides.setdefault(lot["symbol"], set()).add(lot["dir"])
    new = df[(df.status == "abierta") & (df.te >= start) & (df.te >= now - pd.Timedelta(hours=MAX_AGE_H))]
    for r in new.sort_values("te").itertuples():
        if r.kb in lots or r.kb in st["skipped"]:
            continue
        sym = SYMBOL.get(r.mkt)
        why = None
        if sym is None:
            why = "%s no está en Alpaca" % r.mkt
        elif is_crypto(sym) and r.dir == -1:
            why = "Alpaca no deja vender cripto en corto"
        elif r.entry is None or r.stop is None or not r.entry or abs(r.entry - r.stop) <= 0:
            why = "sin entrada o SL"
        else:
            a = asset(sym)
            if not a.get("tradable"):
                why = "%s no se puede operar en Alpaca" % sym
            elif r.dir == -1 and not (a.get("shortable") and a.get("easy_to_borrow")):
                why = "%s no se puede vender en corto" % sym
            elif -r.dir in sides.get(sym, set()):
                why = "ya hay una operación en sentido contrario en %s" % sym
        if why:
            st["skipped"].append(r.kb)
            msgs.append("⏭️ Alpaca · no copio %s %s (%s): %s." % ("compra" if r.dir == 1 else "venta", r.mkt, r.bot, why))
            continue
        if not is_crypto(sym) and not stocks_open:
            continue                     # espera a que abra la bolsa de EE. UU.
        stop_pct = abs(r.entry - r.stop) / r.entry
        px = last_price(sym)
        risk_usd = equity * float(r.eur_riesgo) / CUENTA_VIRTUAL
        qty = risk_usd / (px * stop_pct)
        qty = round(qty, 6) if is_crypto(sym) else int(qty)
        notional = qty * px
        if qty <= 0:
            st["skipped"].append(r.kb)
            msgs.append("⏭️ Alpaca · no copio %s %s (%s): el tamaño sale menor que 1 acción." % (
                "compra" if r.dir == 1 else "venta", r.mkt, r.bot))
            continue
        if notional > float(acct.get("buying_power", 0)) * 0.95:
            st["skipped"].append(r.kb)
            msgs.append("⏭️ Alpaca · no copio %s %s (%s): no hay margen (%s $)." % (
                "compra" if r.dir == 1 else "venta", r.mkt, r.bot, nf(notional, 0)))
            continue
        stop_px = round(px * (1 - r.dir * stop_pct), 2 if px >= 1 else 4)
        lot = dict(symbol=sym, dir=int(r.dir), qty=qty, price=px, stop=stop_px, bot=r.bot, mkt=r.mkt,
                   risk_usd=round(risk_usd, 2), opened=now.isoformat(), stop_id=None)
        if MODO == "demo":
            try:
                o = api("POST", "/v2/orders", {"symbol": sym, "qty": str(qty), "side": "buy" if r.dir == 1 else "sell",
                                               "type": "market", "time_in_force": "gtc" if is_crypto(sym) else "day"})
                time.sleep(2)
                o = api("GET", "/v2/orders/" + o["id"])
                if o.get("filled_avg_price"):
                    lot["price"] = float(o["filled_avg_price"])
                    lot["stop"] = round(lot["price"] * (1 - r.dir * stop_pct), 2 if px >= 1 else 4)
                if not is_crypto(sym):       # orden stop puesta en Alpaca (la cripto la vigila el bot)
                    so = api("POST", "/v2/orders", {"symbol": sym, "qty": str(qty),
                                                    "side": "sell" if r.dir == 1 else "buy", "type": "stop",
                                                    "stop_price": str(lot["stop"]), "time_in_force": "gtc"})
                    lot["stop_id"] = so["id"]
            except Exception as ex:  # noqa: BLE001
                problems.append("no pude abrir %s: %s" % (sym, str(ex)[:120]))
                continue
        lots[r.kb] = lot
        sides.setdefault(sym, set()).add(int(r.dir))
        msgs.append("%s %sAlpaca · %s %s %s (%s)\n🕐 Copiada %s a ~%s $\n🛑 SL: %s $ (%s %% del precio, como el bot)\n"
                    "🎯 TP: el del bot (sin objetivo fijo: la cierro cuando el bot la cierre)\n💶 Riesgo: %s $ (%s %% del saldo)" % (
                        "🟢" if r.dir == 1 else "🔴", "" if MODO == "demo" else "[prueba] ",
                        "compro" if r.dir == 1 else "vendo", nf(qty, 6 if is_crypto(sym) else 0), sym, r.bot,
                        rb.hora_entrada(now, True), nf(lot["price"]), nf(lot["stop"]), nf(stop_pct * 100, 1),
                        nf(risk_usd), nf(float(r.eur_riesgo) / CUENTA_VIRTUAL * 100, 2)))

    if first:
        msgs.insert(0, "🦙 Conector con Alpaca activado en modo %s.\nCuenta de práctica: %s $ de saldo · bolsa de EE. UU. %s.\n"
                       "Copiaré las operaciones NUEVAS de tus bots (desde ahora), con el mismo %% de riesgo y el mismo SL en %%.%s" % (
                           MODO.upper(), nf(equity), "abierta" if stocks_open else "cerrada",
                           "" if MODO == "demo" else "\nEn modo PRUEBA no mando órdenes: solo te digo qué haría."))
    if problems:
        msgs.append("⚠️ Alpaca: " + "; ".join(problems[:5]))
    st["skipped"] = st["skipped"][-500:]
    st["closed"] = st["closed"][-500:]
    for m in msgs:
        rb.send(m)
    json.dump(st, open(STATE, "w"), indent=1, default=str)
    print("Modo %s · saldo %s · abiertas %d · avisos %d" % (MODO, nf(equity), len(lots), len(msgs)))
    for m in msgs:
        print("-", m.replace("\n", " | "))


if __name__ == "__main__":
    if "--test" in sys.argv:
        a = api("GET", "/v2/account")
        rb.send("🦙 Prueba de conexión con Alpaca: OK · cuenta de práctica %s · saldo %s $ · poder de compra %s $" % (
            a.get("account_number"), nf(float(a["equity"])), nf(float(a["buying_power"]))))
        print("ok", a.get("account_number"))
    else:
        main()
