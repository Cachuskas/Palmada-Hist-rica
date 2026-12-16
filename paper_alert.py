#!/usr/bin/env python3
"""
AVISOS A TELEGRAM para el bot simulado (paper_bot.py). NO opera ni usa claves de Binance.

Hace una pasada de paper_bot.py y te manda al movil por Telegram:
  - cada SEÑAL NUEVA (la vela H4 que acaba de cerrar ha dado señal de entrada),
  - cada operacion simulada que se CIERRA (stop, objetivo o tiempo) con su resultado en R,
  - un RESUMEN diario (sirve tambien para saber que el bot sigue vivo).
Nunca manda dos veces el mismo aviso (lo apunta en alert_state.json). Si Telegram falla, reintenta en la siguiente pasada.

Variables de entorno: TELEGRAM_TOKEN (el que da @BotFather) y TELEGRAM_CHAT_ID (tu identificador).
Sin ellas, solo escribe los mensajes en pantalla.

Uso:
  python paper_alert.py                  # una pasada y avisos
  python paper_alert.py --test           # manda un mensaje de prueba
  python paper_alert.py --summary-hour 8 # manda el resumen diario si la hora UTC actual es las 8 (por defecto 8; -1 = nunca)
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import paper_bot as pb
import semaforo as sm  # semáforo 0-4 (solo informativo)

STATE = "alert_state.json"
SIMPLE = os.environ.get("ALERTAS_DETALLADAS", "") != "1"   # alertas de una línea (cuenta virtual)
RISK_EUR = 5.0          # euros que arriesgas en MT5 en cada operacion (el simulador interno usa R, no cambia)



def _escala():
    """Capital real (cuenta.json); los avisos multiplican el riesgo por capital/1000."""
    try:   # dic. 2026: también crece o baja con el saldo de la cuenta (cuenta.py)
        import cuenta
        return cuenta.escala()
    except Exception:  # noqa: BLE001
        try:
            return max(float(json.load(open("cuenta.json"))["capital"]) / 1000.0, 0.01)
        except Exception:  # noqa: BLE001
            return 1.0


ESCALA = _escala()

def send(text):
    """Manda un mensaje a Telegram. Devuelve True si se envio (o si no hay Telegram configurado: solo se imprime)."""
    print(text + "\n")
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return True
    import time
    try:
        for i in range(0, len(text), 3800):
            data = urllib.parse.urlencode({"chat_id": chat, "text": text[i:i + 3800], "disable_web_page_preview": "true"}).encode()
            for intento in range(4):   # dic. 2026: si Telegram dice "demasiados mensajes seguidos" (429), espera y reintenta
                time.sleep(1.1)        # ~1 mensaje por segundo en un mismo chat
                try:
                    with urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data), timeout=30) as r:
                        if r.status != 200:
                            raise RuntimeError(f"HTTP {r.status}")
                    break
                except urllib.error.HTTPError as ex:
                    if ex.code != 429 or intento == 3:
                        raise
                    try:
                        espera = int(json.loads(ex.read().decode())["parameters"]["retry_after"])
                    except Exception:  # noqa: BLE001
                        espera = 5
                    print(f"  (Telegram pide esperar {espera} s)")
                    time.sleep(min(espera, 60) + 1)
        return True
    except Exception as ex:                       # noqa: BLE001
        print(f"  (no pude enviar a Telegram: {str(ex)[:100]})")
        return False


def price(x):
    return f"{x:,.2f}" if x >= 1 else f"{x:.5f}"


def coin(x):
    return f"{x:.4f}" if x < 10 else f"{x:.2f}"


def signal_msg(p):
    side = "🟢 LARGO (compra)" if p["dir"] == 1 else "🔴 CORTO (venta)"
    ref, dist, d = p["ref_price"], p["stop_dist"], p["dir"]
    sl = ref - d * dist
    asset = p["activo"].split("/")[0]
    txt = (f"🪙 SEÑAL {p['activo']} · {p['estrategia'].split()[0]} (simulado)\n{side}\n"
            f"Referencia ~{price(ref)} (la entrada simulada es la apertura de la vela que acaba de empezar)\n"
            f"🛑 Stop inicial ~{price(sl)}  |  sin objetivo: stop dinámico a {pb.TRAIL_ATR:g} ATR del mejor cierre\n"
            f"💶 Arriesga {RISK_EUR * ESCALA:g} € → tamaño ≈ {coin(RISK_EUR * ESCALA / dist)} {asset} "
            f"({RISK_EUR * ESCALA:g} € ÷ {price(dist)} de distancia al stop; precio en USDT, aprox.). "
            f"Deja correr la ganancia (máximo {pb.HOLD // 6} días)\n{p['estrategia']}")
    return sm.with_line(txt, p["dir"], mkt=p["activo"])


def close_msg(r):
    why = {"stop": "STOP", "stop dinámico": "STOP DINÁMICO", "objetivo": "OBJETIVO", "tiempo": "TIEMPO (%d dias)" % (pb.HOLD // 6)}.get(r.motivo, r.motivo)
    return (f"CIERRE {r.activo} · {r.estrategia.split()[0]}\n{r.lado} cerrado por {why}\n"
            f"Entrada {price(r.entry)} → salida {price(r.exit_price)}\n"
            f"{'🎯' if r.R > 0 else '🛑'} Resultado: {r.R:+.2f} R ≈ {r.R * RISK_EUR:+.2f} € con {RISK_EUR:g} € de riesgo (con costes simulados)")


def daily_summary(df, pend, last_bar, paper_start):
    cl = df[df.status == "cerrada"] if len(df) else df
    ab = df[df.status == "abierta"] if len(df) else df
    lines = [f"RESUMEN DIARIO · {datetime.now(timezone.utc):%d-%m %H:%M} UTC",
             f"Simulado desde {paper_start:%d-%m-%Y}. Ultima vela H4 cerrada: {last_bar:%d-%m %H:%M} UTC.",
             f"Operaciones cerradas: {len(cl)} | abiertas: {len(ab)} | señales nuevas: {len(pend)}"]
    if len(cl):
        lines.append(f"R medio de las cerradas: {cl.R.mean():+.2f} | aciertos: {100 * (cl.R > 0).mean():.0f}%")
        lines.append(f"💶 Total: {cl.R.sum():+.1f} R ≈ {cl.R.sum() * RISK_EUR:+.0f} € con {RISK_EUR:g} € por operación")
        for name, *_ in pb.STRATS:
            c = cl[cl.estrategia == name]
            if len(c):
                lines.append(f"  {name.split()[0]}: {len(c)} cerradas, {c.R.mean():+.2f} R medio")
    for _, r in (ab.sort_values("entry_bar").iterrows() if len(ab) else []):   # sin operaciones todavia: no hay columnas
        lines.append(f"ABIERTA {r.activo} {r.estrategia.split()[0]} {r.lado}: entrada {price(r.entry)}, ahora {r.R:+.2f} R")
    if len(cl) < 150:
        lines.append("Con tan pocas operaciones no se puede concluir si gana o pierde.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="manda un mensaje de prueba y sale")
    ap.add_argument("--summary-hour", type=int, default=8, help="hora UTC a la que mandar el resumen diario (def. 8; -1 = nunca)")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("Prueba: el bot de avisos funciona. Recibiras aqui las señales y los cierres.") else 1)

    cfg = pb.load_config()
    paper_start = pd.Timestamp(cfg["paper_start_ms"], unit="ms", tz="UTC")
    df, pend, last_bar = pb.run_once(cfg, quiet=True)
    first_run = not os.path.exists(STATE)
    st = json.load(open(STATE)) if not first_run else {"sent": []}
    sent = set(st["sent"])
    cl = df[df.status == "cerrada"] if len(df) else df
    ev = []                                       # (clave, mensaje)
    for p in pend:
        ev.append((f"sig|{p['estrategia']}|{p['activo']}|{p['signal_bar']}", signal_msg(p) if not SIMPLE else
                   f"📒 Nueva operación en tu cuenta virtual: {'🟢 compra' if p['dir'] == 1 else '🔴 venta'} de "
                   f"{p['activo'].split('/')[0]} · Criptos 4h {p['estrategia'].split()[0]} · riesgo {RISK_EUR:g} € · entra ya."))
    for r in df.sort_values("entry_bar").itertuples() if len(df) else []:   # dic. 2026: aviso de entrada con hora, SL y TP
        import rupturas_bot as rb
        extra = ("🛑 SL dinámico ahora: %s" % rb.num(r.cur_stop)) if r.status == "abierta" and abs(r.cur_stop - r.stop) > 1e-9 else None
        ev.append((f"ent|{r.estrategia}|{r.activo}|{r.entry_bar}", rb.entrada(
            "🪙", r.activo.split("/")[0], "Criptos 4h " + r.estrategia.split()[0], r.dir, r.entry, r.entry_bar, r.stop,
            "sin objetivo fijo (stop dinámico a %g ATR del mejor cierre; máximo %d días)" % (pb.TRAIL_ATR, pb.HOLD // 6),
            RISK_EUR, intradia=True, extra=extra)))
    for r in cl.sort_values("exit_bar").itertuples() if len(cl) else []:
        ev.append((f"close|{r.estrategia}|{r.activo}|{r.entry_bar}", close_msg(r) if not SIMPLE else
                   f"📒 {'🎯' if r.R > 0 else '🛑'} Cerrada en tu cuenta virtual: {r.lado} de {r.activo.split('/')[0]} · "
                   f"Criptos 4h {r.estrategia.split()[0]} ({r.motivo}): " + f"{r.R:+.2f}".replace(".", ",") + " R ≈ "
                   + f"{r.R * RISK_EUR:+.2f}".replace(".", ",") + " €."))
    if first_run:                                 # no inundar con el pasado: lo ya cerrado se da por avisado
        for k, _ in ev:
            if k.startswith(("close|", "ent|")):
                sent.add(k)
        send(f"Avisos activados. Simulado desde {paper_start:%d-%m-%Y %H:%M} UTC con 4 estrategias (S1, S2, S4 y S5) en BTC, ETH y SOL (velas H4). "
             "Te avisare de cada señal, de cada cierre y mandare un resumen diario.")
    new = [(k, m) for k, m in ev if k not in sent]
    for k, m in new:
        if send(m):
            sent.add(k)
    now = datetime.now(timezone.utc)
    daily_key = f"daily|{now:%Y-%m-%d}"
    if a.summary_hour >= 0 and now.hour >= a.summary_hour and daily_key not in sent:   # >=: GitHub a veces retrasa la ejecucion mas de una hora
        if SIMPLE or send(daily_summary(df, pend, last_bar, paper_start)):   # en modo sencillo ya lo cuenta el resumen de las 23:00
            sent.add(daily_key)
    keep = sorted(sent)[-3000:]                   # el archivo no crece sin limite
    json.dump({"sent": keep}, open(STATE, "w"))
    print(f"Pasada completada: {len(new)} avisos nuevos, {len(cl)} operaciones cerradas, {len(pend)} señales nuevas.")


if __name__ == "__main__":
    main()
