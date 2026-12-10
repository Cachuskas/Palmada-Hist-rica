"""
Avisos de noticias que MUEVEN el precio (acciones de EE. UU.), por Telegram.

Cada pasada (GitHub Actions, cada 15 minutos en horario de mercado):
  1. Lee los titulares recientes de Yahoo Finance de cada accion de la lista.
  2. Se queda solo con los de tipo "mueve precio": resultados, previsiones,
     compras y fusiones, FDA, investigaciones, demandas, suspensiones,
     cambios de recomendacion, ampliaciones de capital, despidos, etc.
     Descarta los articulos de opinion ("acciones para comprar", "deberias...").
  3. Mira el precio en velas de 5 minutos y solo avisa si ya esta reaccionando:
     se ha movido al menos MIN_MOVE_NEWS % desde la publicacion de la noticia,
     o al menos MIN_MOVE_DAY % en el dia.
  4. Manda un aviso por noticia a Telegram y no repite ninguno (news_state.json).

La flecha es la reaccion HASTA AHORA, no una prediccion.

Uso:
  python news_alert.py            # una pasada
  python news_alert.py --test     # manda un mensaje de prueba
  python news_alert.py --dry-run  # muestra lo que mandaria, sin enviar ni guardar
"""
import argparse
import email.utils
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

# ------------------------------------------------------------------ ajustes
WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD", "NFLX", "AVGO",
    "PLTR", "COIN", "MU", "INTC", "JPM", "BAC", "XOM", "UBER", "SHOP", "SMCI",
    "MSTR", "HOOD", "SOFI", "BA", "DIS", "WMT", "COST", "CRM", "ORCL", "ARM",
]
# Nombres con los que los titulares citan a cada empresa (la noticia tiene que hablar de ELLA)
NAMES = {
    "AAPL": ["apple"], "MSFT": ["microsoft"], "NVDA": ["nvidia"], "TSLA": ["tesla"],
    "AMZN": ["amazon", "aws"], "META": ["meta platforms", "meta ", "facebook", "instagram"],
    "GOOGL": ["alphabet", "google", "youtube", "waymo"], "AMD": ["amd", "advanced micro"],
    "NFLX": ["netflix"], "AVGO": ["broadcom"], "PLTR": ["palantir"], "COIN": ["coinbase"],
    "MU": ["micron"], "INTC": ["intel"], "JPM": ["jpmorgan", "jp morgan", "jpm"],
    "BAC": ["bank of america", "bofa"], "XOM": ["exxon"], "UBER": ["uber"], "SHOP": ["shopify"],
    "SMCI": ["super micro", "supermicro"], "MSTR": ["strategy", "microstrategy", "saylor"],
    "HOOD": ["robinhood"], "SOFI": ["sofi"], "BA": ["boeing"], "DIS": ["disney"],
    "WMT": ["walmart"], "COST": ["costco"], "CRM": ["salesforce"], "ORCL": ["oracle"],
    "ARM": ["arm holdings", "arm "],
}
MAX_AGE_MIN = 90        # solo noticias publicadas en los ultimos 90 minutos
MIN_MOVE_NEWS = 1.5     # % movido desde la publicacion de la noticia
MIN_MOVE_DAY = 3.0      # o % movido en el dia (desde el cierre anterior)
ACCOUNT = 1000.0        # capital de la cuenta (simulada)
RISK = 10.0             # riesgo maximo por operacion (1 %)
RR = 2.0                # objetivo = 2 veces el riesgo
MAX_CHASE = 6.0         # si ya se ha movido mas de un 6 % desde la noticia, es tarde
MAX_GIVEBACK = 0.30     # si ya ha devuelto mas del 30 % del movimiento, se esta dando la vuelta
SIGNALS = "news_signals.csv"   # registro de cada veredicto, para medir aciertos mas adelante
STATE = "news_state.json"
CONFIG = "news_config.json"   # opcional: {"watchlist": [...], "min_move_news": 1.5, "min_move_day": 3.0}
UA = "Mozilla/5.0 (compatible; news-alert/1.0)"
MADRID = None  # se calcula en hora_madrid()

# Tipos de noticia que suelen mover precio: (etiqueta, impacto, palabras clave)
CATEGORIES = [
    ("Suspension de cotizacion", "alto", r"\bhalt(ed|s)?\b|trading (halt|suspended)"),
    ("Quiebra", "alto", r"bankrupt|chapter 11|insolven"),
    ("Resultados", "alto", r"\bearnings\b|quarterly results|\bq[1-4]\b.*(results|revenue|profit|loss)|beats? (estimates|expectations)|miss(es|ed)? (estimates|expectations)|\beps\b"),
    ("Prevision", "alto", r"\bguidance\b|\boutlook\b|forecast|raises? (its )?(full-year|annual)|cuts? (its )?(full-year|annual)|lowers? (its )?(full-year|annual)"),
    ("Compra o fusion", "alto", r"\bacquir|\bmerger\b|\bbuyout\b|takeover|to buy\b|agrees? to (buy|acquire)|deal to"),
    ("FDA / aprobacion", "alto", r"\bfda\b|approval|clinical trial|phase (2|3|ii|iii)"),
    ("Investigacion o regulacion", "alto", r"\bsec\b (probe|charges|investigat)|\bdoj\b|antitrust|investigation|subpoena|\bprobe\b|fine[sd]?\b|sanction|\bban(s|ned)?\b"),
    ("Directivos", "medio", r"\bceo\b.*(resign|step|depart|fired|oust|exit|appoint|name)|(resign|steps down|ousted)"),
    ("Analistas", "medio", r"\bupgrade|\bdowngrade|price target|initiat(es|ed) coverage"),
    ("Ampliacion de capital", "medio", r"\boffering\b|share sale|dilut|convertible notes"),
    ("Recompra o dividendo", "medio", r"buyback|repurchase|dividend (hike|cut|increase|suspend)"),
    ("Despidos o reestructuracion", "medio", r"layoff|job cuts|restructur|cut(s|ting)? .* jobs"),
    ("Demanda", "medio", r"lawsuit|\bsues?\b|\bsued\b|settlement|verdict"),
    ("Contrato o producto", "medio", r"\bcontract\b|\bpartnership\b|\blaunch|\brecall"),
    ("Aranceles / macro", "medio", r"tariff|export (ban|control|restriction)|\bfed\b|rate (cut|hike)"),
]
# Articulos de opinion o listas que no mueven precio
NOISE = re.compile(
    r"stocks? to (buy|watch|own)|should you|is it (time|too late)|here'?s (why|what)|"
    r"\btop \d+\b|\bbest \w+ stocks?\b|\d+ (reasons|things)|could (soar|make you)|"
    r"millionaire|forever|motley|zacks rank|vs\.? .* which|better buy|what to (know|expect)|"
    r"wouldn'?t buy|why i|\banalysis\b|questions answered|poised to|preview|ahead of|"
    r"\bpodcast\b|\bvideo\b|morning (brief|briefing)|stock market today",
    re.I,
)


# ------------------------------------------------------------------ red
def get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def headlines(ticker):
    url = "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%s&region=US&lang=en-US" % ticker
    root = ET.fromstring(get(url))
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        guid = (it.findtext("guid") or link or title).strip()
        pub = it.findtext("pubDate")
        try:
            when = email.utils.parsedate_to_datetime(pub).astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        out.append({"title": title, "link": link, "guid": guid, "when": when})
    return out


def bars(ticker):
    """Velas de 5 minutos de hoy (con pre y post mercado) y el cierre anterior."""
    last = None
    for host in ("query2", "query1"):
        try:
            url = ("https://%s.finance.yahoo.com/v8/finance/chart/%s?range=2d&interval=5m&includePrePost=true"
                   % (host, ticker))
            res = json.loads(get(url))["chart"]["result"][0]
            ts = res.get("timestamp") or []
            q = res["indicators"]["quote"][0]
            closes, highs, lows = q.get("close") or [], q.get("high") or [], q.get("low") or []
            pts = [(datetime.fromtimestamp(t, timezone.utc), c, h, l)
                   for t, c, h, l in zip(ts, closes, highs, lows) if None not in (c, h, l)]
            prev = res["meta"].get("chartPreviousClose") or res["meta"].get("previousClose")
            # cierre anterior real = ultimo precio de la sesion regular de ayer si hay 2 dias
            reg_prev = res["meta"].get("regularMarketPreviousClose") or prev
            return pts, reg_prev
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def price_at(pts, when):
    """Ultimo precio cerrado en o antes de 'when'."""
    before = [p[1] for p in pts if p[0] + timedelta(minutes=5) <= when]
    return before[-1] if before else None


# ------------------------------------------------------------------ logica
def mentions(tk, title, cfg_names=None):
    t = " " + title.lower() + " "
    names = (cfg_names or {}).get(tk) or NAMES.get(tk) or []
    if re.search(r"(^|[^a-z])%s([^a-z]|$)" % re.escape(tk.lower()), t) and len(tk) >= 3:
        return True
    return any(n in t for n in names)


def classify(title):
    if NOISE.search(title):
        return None
    t = title.lower()
    for label, impact, rx in CATEGORIES:
        if re.search(rx, t):
            return label, impact
    return None


def pct(a, b):
    return (a / b - 1) * 100 if a and b else None


def fmt_pct(x):
    return ("+" if x >= 0 else "−") + ("%.1f" % abs(x)).replace(".", ",") + " %"


def hora_madrid(dt):
    # Madrid: UTC+1 en invierno, UTC+2 en verano (ultimo domingo de marzo a ultimo de octubre)
    y = dt.year

    def last_sunday(month):
        d = datetime(y, month + 1, 1, tzinfo=timezone.utc) - timedelta(days=1)
        return d - timedelta(days=(d.weekday() + 1) % 7)
    start = last_sunday(3).replace(hour=1)
    end = last_sunday(10).replace(hour=1)
    off = 2 if start <= dt < end else 1
    return (dt + timedelta(hours=off)).strftime("%H:%M")


def ny_time(dt):
    """Hora de Nueva York (EST UTC-5 / EDT UTC-4: segundo domingo de marzo a primer domingo de noviembre)."""
    y = dt.year

    def nth_sunday(month, n):
        d = datetime(y, month, 1, tzinfo=timezone.utc)
        d += timedelta(days=(6 - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    start = nth_sunday(3, 2).replace(hour=7)    # 2:00 EST = 7:00 UTC
    end = nth_sunday(11, 1).replace(hour=6)     # 2:00 EDT = 6:00 UTC
    return dt - timedelta(hours=4 if start <= dt < end else 5)


def verdict(impact, label, pts, p_news, when, now, move_news):
    """Regla de continuacion tras una noticia. Devuelve dict con el veredicto y, si es entrar, el plan."""
    ny = ny_time(now)
    mins = ny.hour * 60 + ny.minute
    why = []
    if impact != "alto" and label != "Analistas":
        why.append("noticia de impacto medio")
    if not (9 * 60 + 45 <= mins <= 15 * 60 + 30):
        why.append("fuera de la ventana de entrada (de 15:45 a 21:30 de Madrid)")
    if p_news is None:
        why.append("no hay precio de cuando salio la noticia")
    if why:
        return {"entrar": False, "why": why}
    after = [p for p in pts if p[0] + timedelta(minutes=5) > when]
    if not after:
        return {"entrar": False, "why": ["todavia no hay velas despues de la noticia"]}
    up = move_news > 0
    p_now = pts[-1][1]
    ext = max(p[2] for p in after) if up else min(p[3] for p in after)
    move_abs = abs(ext - p_news)
    giveback = abs(ext - p_now) / move_abs if move_abs else 1
    if abs(move_news) > MAX_CHASE:
        why.append("ya se ha movido mas de un %d %% desde la noticia: entrar ahora es perseguir el precio" % MAX_CHASE)
    if giveback > MAX_GIVEBACK:
        why.append("ya ha devuelto el %d %% del movimiento: se esta dando la vuelta" % round(giveback * 100))
    last_o = pts[-2][1] if len(pts) > 1 else p_news
    if (up and p_now < last_o) or (not up and p_now > last_o):
        why.append("la ultima vela de 5 minutos va en contra")
    if why:
        return {"entrar": False, "why": why}
    entry = p_now
    stop = (p_news + p_now) / 2               # si devuelve la mitad de la reaccion, la idea ya no vale
    risk = abs(entry - stop)
    if risk <= 0 or risk / entry < 0.003:
        return {"entrar": False, "why": ["el stop quedaria demasiado cerca del precio"]}
    target = entry + RR * risk if up else entry - RR * risk
    qty = int(min(RISK / risk, ACCOUNT / entry))
    if qty < 1:
        return {"entrar": False, "why": ["con %d $ de riesgo no llega ni a 1 accion" % RISK]}
    return {"entrar": True, "lado": "COMPRA" if up else "VENTA (corto)", "entry": entry, "sl": stop,
            "tp": target, "qty": qty, "loss": qty * risk,
            "why": ["noticia de impacto %s, el precio sigue la reaccion (%s) sin darse la vuelta" % (
                impact, fmt_pct(move_news))]}


def log_signal(now, tk, label, v):
    new = not os.path.exists(SIGNALS)
    with open(SIGNALS, "a") as f:
        if new:
            f.write("fecha_utc,accion,tipo,veredicto,lado,entrada,sl,tp,acciones\n")
        if v["entrar"]:
            f.write("%s,%s,%s,ENTRAR,%s,%.2f,%.2f,%.2f,%d\n" % (
                now.strftime("%Y-%m-%d %H:%M"), tk, label, v["lado"], v["entry"], v["sl"], v["tp"], v["qty"]))
        else:
            f.write("%s,%s,%s,DEJAR PASAR,,,,,\n" % (now.strftime("%Y-%m-%d %H:%M"), tk, label))


def send(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    print(text + "\n")
    if not token or not chat:
        print("  (faltan TELEGRAM_TOKEN o TELEGRAM_CHAT_ID: no se envia)")
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "disable_web_page_preview": "true"}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(
                "https://api.telegram.org/bot%s/sendMessage" % token, data=data), timeout=30) as r:
            return r.status == 200
    except Exception as ex:  # noqa: BLE001
        print("  (no pude enviar a Telegram: %s)" % str(ex)[:100])
        return False


def message(tk, label, impact, h, p_news, p_now, prev, move_news, move_day):
    arrow = "🟢 ↑" if (move_news if move_news is not None else move_day) >= 0 else "🔴 ↓"
    lines = [
        "%s %s  %s desde la noticia" % (arrow, tk, fmt_pct(move_news)) if move_news is not None
        else "%s %s  %s en el dia" % (arrow, tk, fmt_pct(move_day)),
        "Tipo: %s (impacto %s) · publicada %s (Madrid)" % (label, impact, hora_madrid(h["when"])),
        "Titular: %s" % h["title"],
    ]
    det = []
    if p_news:
        det.append("al publicarse %.2f → ahora %.2f" % (p_news, p_now))
    else:
        det.append("ahora %.2f" % p_now)
    if move_day is not None:
        det.append("dia %s" % fmt_pct(move_day))
    lines.append(" · ".join(det))
    return lines


def verdict_lines(v):
    if v["entrar"]:
        out = ["",
               "✅ VEREDICTO: ENTRAR · %s" % v["lado"],
               "Entrada %.2f · SL %.2f · TP %.2f (2:1)" % (v["entry"], v["sl"], v["tp"]),
               "%d acciones · perdida maxima ~%.0f $ si salta el SL" % (v["qty"], v["loss"])]
    else:
        out = ["", "⛔ VEREDICTO: DEJAR PASAR"]
    out += ["Por que: " + "; ".join(v["why"]) + ".",
            "Regla automatica sin probar todavia, no una prediccion ni asesoramiento financiero."]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.test:
        sys.exit(0 if send("Prueba: los avisos de noticias funcionan. Solo te llegaran noticias que ya muevan el precio.") else 1)

    cfg = json.load(open(CONFIG)) if os.path.exists(CONFIG) else {}
    watch = cfg.get("watchlist", WATCHLIST)
    min_news = float(cfg.get("min_move_news", MIN_MOVE_NEWS))
    min_day = float(cfg.get("min_move_day", MIN_MOVE_DAY))
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"sent": {}}
    sent = st.get("sent", {})
    now = datetime.now(timezone.utc)
    nuevos, revisadas, errores = 0, 0, 0

    for tk in watch:
        try:
            hs = headlines(tk)
        except Exception as e:  # noqa: BLE001
            errores += 1
            print("  %s: titulares no disponibles (%s)" % (tk, str(e)[:60]))
            continue
        fresh = []
        for h in hs:
            if h["guid"] in sent or now - h["when"] > timedelta(minutes=MAX_AGE_MIN):
                continue
            c = classify(h["title"])
            if c and mentions(tk, h["title"], cfg.get("names")):
                fresh.append((h, c))
        if not fresh:
            continue
        try:
            pts, prev = bars(tk)
        except Exception as e:  # noqa: BLE001
            errores += 1
            print("  %s: precios no disponibles (%s)" % (tk, str(e)[:60]))
            continue
        if not pts:
            continue
        pts = [p for p in pts if p[0] + timedelta(minutes=5) <= now]   # solo velas cerradas
        if not pts:
            continue
        p_now = pts[-1][1]
        move_day = pct(p_now, prev)
        avisado = False
        rank = {"alto": 0, "medio": 1}
        for h, (label, impact) in sorted(fresh, key=lambda x: rank[x[1][1]]):
            if avisado:            # como mucho un aviso por accion y pasada
                break
            revisadas += 1
            p_news = price_at(pts, h["when"])
            move_news = pct(p_now, p_news)
            if move_news is not None:      # tiene que moverse DESPUES de publicarse
                reacts = abs(move_news) >= min_news
            else:                          # noticia anterior a los datos: vale el movimiento del dia
                reacts = move_day is not None and abs(move_day) >= min_day
            if not reacts:
                print("  %s: '%s' sin reaccion suficiente (noticia %s, dia %s)" % (
                    tk, h["title"][:60],
                    "-" if move_news is None else "%.1f%%" % move_news,
                    "-" if move_day is None else "%.1f%%" % move_day))
                continue   # no se marca: si reacciona en la siguiente pasada, avisara
            v = verdict(impact, label, pts, p_news, h["when"], now, move_news if move_news is not None else 0)
            text = "\n".join(message(tk, label, impact, h, p_news, p_now, prev, move_news, move_day) + verdict_lines(v))
            if a.dry_run:
                print(text + "\n")
                nuevos += 1
                avisado = True
            elif send(text):
                sent[h["guid"]] = now.isoformat()
                log_signal(now, tk, label, v)
                nuevos += 1
                avisado = True
        time.sleep(0.3)

    # olvidar avisos de hace mas de 3 dias
    cutoff = now - timedelta(days=3)
    sent = {k: v for k, v in sent.items() if datetime.fromisoformat(v) > cutoff}
    if not a.dry_run:
        json.dump({"sent": sent}, open(STATE, "w"), indent=0)
    print("Pasada completada: %d acciones, %d noticias de impacto revisadas, %d avisos, %d errores." % (
        len(watch), revisadas, nuevos, errores))


if __name__ == "__main__":
    main()
