"""
AVISO DE STOP CERCANO (simulado) -> Telegram. Pasa cada hora.

Lee las posiciones abiertas de cuenta_operaciones.csv (la cuenta virtual que escribe el resumen diario), mira el
precio actual en Yahoo y avisa cuando una posicion esta cerca de su stop:
  - "cerca": queda menos del 25 % de la distancia inicial entre la entrada y el stop (o menos del 0,3 % del precio).
  - "tocado": el precio ya ha pasado el stop (el bot la cerrara en su siguiente pasada).
Cada aviso se manda una sola vez por posicion (guarda lo enviado en alerta_stop_state.json).

No cambia nada de los bots ni de la cuenta: solo avisa. Las criptos se miran en Yahoo (USD) y los bots usan Binance
(USDT): puede haber unas decimas de diferencia.

Uso:
  python alerta_stop.py          # una pasada
  python alerta_stop.py --test   # mensaje de prueba
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

import rupturas_bot as rb

CSV, STATE = "cuenta_operaciones.csv", "alerta_stop_state.json"
NEAR_FRAC, NEAR_PCT = 0.25, 0.003
UA = "Mozilla/5.0"
SYMBOLS = {m[0]: m[1] for m in rb.MARKETS}
SYMBOLS.update({"ETH": "ETH-USD", "MICROSOFT": "MSFT", "TESLA": "TSLA"})


def price(symbol):
    for host in ("query2", "query1"):
        try:
            url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=1d&interval=5m" % (
                host, urllib.parse.quote(symbol))
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}),
                                                  timeout=30).read())["chart"]["result"][0]
            p = r["meta"].get("regularMarketPrice")
            if p:
                return float(p)
            closes = [c for c in r["indicators"]["quote"][0]["close"] if c is not None]
            return float(closes[-1]) if closes else None
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return None


def num(x):
    return ("%.2f" % x) if abs(x) >= 10 else ("%.4f" % x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        rb.send("🔔 Prueba: el aviso de stop cercano funciona.")
        return
    if not os.path.exists(CSV):
        print("no hay cuenta_operaciones.csv")
        return
    df = pd.read_csv(CSV)
    df = df[df.status == "abierta"]
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    vivas, cache = set(), {}
    for _, t in df.iterrows():
        key = "%s|%s" % (t.bot, t.kb)
        vivas.add(key)
        sym = SYMBOLS.get(t.mercado)
        if not sym:
            continue
        if sym not in cache:
            cache[sym] = price(sym)
        p = cache[sym]
        if p is None:
            continue
        d, entry, stop = int(t.dir), float(t.entry), float(t.stop)
        dist = (p - stop) * d                         # > 0: aun no ha tocado el stop
        R_now = (p - entry) * d / abs(entry - stop) if entry != stop else 0.0
        lado = "compra" if d == 1 else "venta"
        if dist <= 0:
            nivel, txt = "tocado", "🛑 STOP TOCADO"
        elif dist <= max(NEAR_FRAC * abs(entry - stop), NEAR_PCT * p):
            nivel, txt = "cerca", "⚠️ Cerca del stop"
        else:
            continue
        if nivel in state.get(key, []):
            continue
        rb.send("%s · %s %s (%s)\nEntrada %s · Stop %s · Ahora %s (%+.2fR)\nFalta %s hasta el stop (%.2f %%)%s" % (
            txt, t.mercado, lado, t.bot, num(entry), num(stop), num(p), R_now, num(max(dist, 0)),
            100 * max(dist, 0) / p,
            "\nEl bot la cerrará en su siguiente pasada." if nivel == "tocado" else ""))
        state.setdefault(key, []).append(nivel)
    state = {k: v for k, v in state.items() if k in vivas}
    json.dump(state, open(STATE, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
