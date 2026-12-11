"""
Resumen de noticias antes de la apertura de EE. UU. -> Telegram.

Usa tools/news.py (titulares de Yahoo Finance y cuanto se mueve cada accion desde el
cierre anterior) y manda un mensaje con las acciones que se mueven por una noticia.
La flecha es la reaccion hasta ahora, no una prediccion.

Uso:
  python acciones/news_brief.py           # solo actua de 8:55 a 9:50 de Nueva York (14:55-15:50 Madrid)
  python acciones/news_brief.py --force   # a cualquier hora (para probar)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import news_alert as na  # noqa: E402  (mismo filtro de titulares que los avisos de noticias)

MIN_MOVE = 2.0   # % desde el cierre anterior para considerar que se mueve
SHOW = 8         # acciones como mucho en el mensaje
TAGS_ES = {"earnings": "resultados", "analyst": "analistas", "deal": "compra/fusión", "halt": "suspensión",
           "regulatory": "regulación", "macro": "macro", "guidance": "previsión", "legal": "demanda",
           "management": "directivos", "offering": "ampliación", "product": "producto"}


def pct(x):
    return ("+" if x >= 0 else "−") + ("%.1f" % abs(x)).replace(".", ",") + " %"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ny = tg.ny_now()
    closed = tg.trading_day_name(ny.date())
    if closed:
        print("Mercado cerrado (%s): no se envia nada." % closed)
        return
    mins = ny.hour * 60 + ny.minute
    # Ventana amplia (8:30-11:30 Nueva York = 14:30-17:30 Madrid) porque GitHub retrasa las tareas;
    # se manda una sola vez al dia.
    if not a.force:
        if not (8 * 60 + 30 <= mins <= 11 * 60 + 30):
            print("Fuera de la ventana (son las %s en Nueva York): no se envia nada." % ny.strftime("%H:%M"))
            return
        if tg.done_today("brief", ny.date()):
            print("El resumen de hoy ya se mando.")
            return

    code, d, err = tg.tool("news", "--tickers", *tg.WATCHLIST, "--hours", "16", "--no-sec", "--dry-run",
                           "--move-pct", str(MIN_MOVE), "--json")
    hora = tg.madrid_now()
    if d is None:
        tg.send("⚠️ %s Noticias: sin datos.\n%s" % (hora, err[:300]))
        sys.exit(1)
    moves = {m["ticker"]: m for m in d.get("moves", []) if m.get("pct") is not None}
    items = d.get("items", [])

    def headline(tk):
        """El titular mas reciente que hable de ESA empresa y sea de los que mueven precio."""
        good = []
        for i in items:
            if tk not in (i.get("touches") or [i.get("ticker")]):
                continue
            c = na.classify(i.get("title", ""))
            if c and na.mentions(tk, i.get("title", "")):
                good.append((i.get("time", ""), c, i))
        good.sort(key=lambda x: x[0], reverse=True)
        return good[0] if good else None

    movers = sorted([m for m in moves.values() if abs(m["pct"]) >= MIN_MOVE], key=lambda m: -abs(m["pct"]))
    titulo = "Noticias antes de la apertura" if mins < 9 * 60 + 30 else "Noticias del día (la bolsa ya ha abierto)"
    lines = ["📰 %s · %s (abre a las %s)" % (hora, titulo, tg.ny_to_madrid("09:30")), ""]
    if not movers:
        lines.append("Nada relevante: ninguna de las %d acciones se mueve más de un %d %% antes de abrir." % (
            len(tg.WATCHLIST), MIN_MOVE))
    else:
        for m in movers[:SHOW]:
            arrow = "🟢 ↑" if m["pct"] >= 0 else "🔴 ↓"
            h = headline(m["ticker"])
            if h:
                _, (label, impact), it = h
                lines.append("%s %s %s · %s (impacto %s)\n   %s" % (
                    arrow, m["ticker"], pct(m["pct"]), label, impact, it["title"][:140]))
            else:
                lines.append("%s %s %s · sin noticia propia: se mueve con el sector o el mercado" % (
                    arrow, m["ticker"], pct(m["pct"])))
        withnews = [m["ticker"] for m in movers if headline(m["ticker"])][:3]
        if withnews:
            lines += ["", "👀 Qué vigilar en la apertura (se mueven por una noticia suya): %s." % ", ".join(withnews)]
    lines += ["", "La flecha es la reacción hasta ahora, no una predicción. No es asesoramiento financiero."]
    ok = tg.send("\n".join(lines))
    if ok and not a.force:
        tg.mark_done("brief", ny.date())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
