"""Utilidades comunes: enviar a Telegram, ejecutar las herramientas y la hora de Nueva York."""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "tools")

# Lista de acciones liquidas que se vigilan (puedes cambiarla)
WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "AMD", "NFLX", "AVGO",
    "PLTR", "COIN", "MU", "INTC", "JPM", "BAC", "XOM", "UBER", "SHOP", "SMCI",
    "MSTR", "HOOD", "SOFI", "BA", "DIS", "WMT", "COST", "CRM", "ORCL", "ARM",
    "QCOM", "TSM", "ADBE", "PYPL", "SNOW", "CRWD", "PANW", "LLY", "UNH", "NKE",
]
ACCOUNT = 1000.0   # capital (cuenta demo)
RISK = 10.0        # riesgo maximo por operacion (1 %)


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


def tool(name, *args, timeout=600):
    """Ejecuta tools/<name>.py y devuelve (codigo, json o None, stderr)."""
    cmd = [sys.executable, "-I", os.path.join(TOOLS, name + ".py")] + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=HERE)
    try:
        data = json.loads(p.stdout) if p.stdout.strip() else None
    except ValueError:
        data = None
    return p.returncode, data, (p.stderr or p.stdout).strip()


def _nth_sunday(y, month, n):
    d = datetime(y, month, 1, tzinfo=timezone.utc)
    d += timedelta(days=(6 - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_sunday(y, month):
    d = datetime(y, month + 1, 1, tzinfo=timezone.utc) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def ny_offset(utc):
    edt = _nth_sunday(utc.year, 3, 2).replace(hour=7) <= utc < _nth_sunday(utc.year, 11, 1).replace(hour=6)
    return 4 if edt else 5


def madrid_offset(utc):
    cest = _last_sunday(utc.year, 3).replace(hour=1) <= utc < _last_sunday(utc.year, 10).replace(hour=1)
    return 2 if cest else 1


def ny_now():
    utc = datetime.now(timezone.utc)
    return utc - timedelta(hours=ny_offset(utc))


def ny_to_madrid(hhmm, day=None):
    """'10:15' de Nueva York -> '16:15' de Madrid (el dia de hoy)."""
    utc = datetime.now(timezone.utc)
    h, m = [int(x) for x in hhmm.split(":")]
    base = datetime(utc.year, utc.month, utc.day, h, m, tzinfo=timezone.utc) + timedelta(hours=ny_offset(utc))
    return (base + timedelta(hours=madrid_offset(base))).strftime("%H:%M")


def madrid_now():
    utc = datetime.now(timezone.utc)
    return (utc + timedelta(hours=madrid_offset(utc))).strftime("%H:%M")


STATE = os.path.join(os.path.dirname(HERE), "acciones_state.json")


def done_today(key, day):
    """True si el aviso 'key' ya se mando hoy (evita duplicados cuando GitHub lanza dos veces)."""
    try:
        st = json.load(open(STATE))
    except (OSError, ValueError):
        return False
    return st.get("date") == day.isoformat() and key in st.get("done", [])


def mark_done(key, day):
    try:
        st = json.load(open(STATE))
    except (OSError, ValueError):
        st = {}
    if st.get("date") != day.isoformat():
        st = {"date": day.isoformat(), "done": []}
    st["done"].append(key)
    json.dump(st, open(STATE, "w"))


def trading_day_name(day):
    """None si la bolsa abre ese dia; si no, el motivo."""
    sys.path.insert(0, TOOLS)
    import scan  # noqa: E402
    if day.weekday() >= 5:
        return "fin de semana"
    return scan.NYSE_HOLIDAYS.get(day.isoformat())
