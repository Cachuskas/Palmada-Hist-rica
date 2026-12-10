#!/usr/bin/env python3
"""
Backtester multitemporal.
- Entrada: señal en velas de --tf minutos (se entra en la apertura de la vela siguiente).
- Filtro: tendencia en las temporalidades de --trends = precio sobre/bajo EMA(50).
  Si no coinciden entre sí y con la señal, no se entra.
- Salida: stop = ATR(14) * atr_mult, take profit = 2 x el riesgo (RR 2:1).
- Prueba 21 estrategias y las ordena por expectativa (R por operación).

Uso:
  python backtest.py --csv datos_m1.csv                         # entrada M1, tendencia M5 y M10
  python backtest.py --csv datos_m1.csv --tf 5 --trends 15,30   # entrada M5, tendencia M15 y M30
  python backtest.py --synthetic --tf 5 --trends 15,30          # datos inventados, para probar

CSV: columnas timestamp, open, high, low, close, volume (velas de 1 minuto).
"""
import argparse

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- indicadores
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n).mean()


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _prev(x):
    return x.shift() if isinstance(x, pd.Series) else x


def crossed_up(a, b):
    return (a > b) & (_prev(a) <= _prev(b))


def crossed_down(a, b):
    return (a < b) & (_prev(a) >= _prev(b))


def first(cond):
    """Solo la primera vela en la que se cumple la condición."""
    return cond & ~cond.shift(1, fill_value=False)


def sig(long, short):
    """Condiciones booleanas -> señal +1 / -1 / 0."""
    return long.astype(int) - short.astype(int)


# ---------------------------------------------------------------- estrategias
def s_ema_cross(d):
    f, s = ema(d.close, 9), ema(d.close, 21)
    return sig(crossed_up(f, s), crossed_down(f, s))


def s_macd(d):
    m = ema(d.close, 12) - ema(d.close, 26)
    sg = ema(m, 9)
    return sig(crossed_up(m, sg), crossed_down(m, sg))


def s_adx_di(d, n=14):
    up, dn = d.high.diff(), -d.low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    a = atr(d, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False).mean()
    return sig(crossed_up(pdi, mdi) & (adx > 20), crossed_down(pdi, mdi) & (adx > 20))


def s_supertrend(d, n=10, mult=3.0):
    a = atr(d, n).values
    hl2 = ((d.high + d.low) / 2).values
    c = d.close.values
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fub, flb = ub.copy(), lb.copy()
    trend = np.ones(len(c), dtype=int)
    for i in range(1, len(c)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if trend[i - 1] == 1:
            trend[i] = -1 if c[i] < flb[i] else 1
        else:
            trend[i] = 1 if c[i] > fub[i] else -1
    t = pd.Series(trend, index=d.index)
    return sig((t == 1) & (t.shift() == -1), (t == -1) & (t.shift() == 1))


def s_ichimoku(d):
    tk = (d.high.rolling(9).max() + d.low.rolling(9).min()) / 2
    kj = (d.high.rolling(26).max() + d.low.rolling(26).min()) / 2
    return sig(crossed_up(tk, kj), crossed_down(tk, kj))


def s_rsi(d):
    r = rsi(d.close)
    return sig((r > 30) & (r.shift() <= 30), (r < 70) & (r.shift() >= 70))


def s_bollinger(d):
    m, sd = sma(d.close, 20), d.close.rolling(20).std()
    up, lo = m + 2 * sd, m - 2 * sd
    c = d.close
    return sig((c > lo) & (c.shift() <= lo.shift()), (c < up) & (c.shift() >= up.shift()))


def s_stoch(d):
    ll, hh = d.low.rolling(14).min(), d.high.rolling(14).max()
    k = 100 * (d.close - ll) / (hh - ll).replace(0, np.nan)
    dd = sma(k, 3)
    return sig(crossed_up(k, dd) & (k < 25), crossed_down(k, dd) & (k > 75))


def s_vwap(d, n=60):
    tp = (d.high + d.low + d.close) / 3
    v = (tp * d.volume).rolling(n).sum() / d.volume.rolling(n).sum().replace(0, np.nan)
    dev = d.close - v
    z = dev / dev.rolling(n).std().replace(0, np.nan)
    return sig(crossed_up(z, -2.0), crossed_down(z, 2.0))


def s_williams(d):
    hh, ll = d.high.rolling(14).max(), d.low.rolling(14).min()
    w = -100 * (hh - d.close) / (hh - ll).replace(0, np.nan)
    return sig(crossed_up(w, -80.0), crossed_down(w, -20.0))


def s_donchian(d, n=20):
    return sig(first(d.close > d.high.rolling(n).max().shift()),
               first(d.close < d.low.rolling(n).min().shift()))


def s_keltner(d):
    m, a = ema(d.close, 20), atr(d, 10)
    return sig(first(d.close > m + 2 * a), first(d.close < m - 2 * a))


def s_atr_breakout(d):
    a, pc = atr(d, 14).shift(), d.close.shift()
    return sig(first(d.close > pc + 1.5 * a), first(d.close < pc - 1.5 * a))


def s_heikin(d):
    hc = ((d.open + d.high + d.low + d.close) / 4).values
    ho = np.empty(len(d))
    ho[0] = (d.open.values[0] + d.close.values[0]) / 2
    for i in range(1, len(d)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    green = pd.Series(hc > ho, index=d.index)
    prev = green.shift(1, fill_value=green.iloc[0])
    return sig(green & ~prev, ~green & prev)


def s_engulfing(d):
    o, c = d.open, d.close
    bull = (c > o) & (c.shift() < o.shift()) & (c >= o.shift()) & (o <= c.shift())
    bear = (c < o) & (c.shift() > o.shift()) & (c <= o.shift()) & (o >= c.shift())
    return sig(bull, bear)


def s_cci(d, n=20):
    tp = (d.high + d.low + d.close) / 3
    ma = sma(tp, n)
    md = tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (tp - ma) / (0.015 * md.replace(0, np.nan))
    return sig(crossed_up(cci, -100.0), crossed_down(cci, 100.0))


def s_volume_spike(d):
    spike = d.volume > 3 * d.volume.rolling(20).mean().shift()
    return sig(spike & (d.close > d.open), spike & (d.close < d.open))


def s_roc(d):
    r = d.close.pct_change(10)
    return sig(crossed_up(r, 0.0), crossed_down(r, 0.0))


def s_ema_align(d):
    a, b, c = ema(d.close, 8), ema(d.close, 21), ema(d.close, 55)
    return sig(first((a > b) & (b > c)), first((a < b) & (b < c)))


def s_pinbar(d):
    body = (d.close - d.open).abs()
    rng = (d.high - d.low).replace(0, np.nan)
    lower = np.minimum(d.open, d.close) - d.low
    upper = d.high - np.maximum(d.open, d.close)
    hammer = (lower > 2 * body) & (lower > 0.6 * rng)
    star = (upper > 2 * body) & (upper > 0.6 * rng)
    return sig(hammer, star)


def s_fibonacci(d, swing_min=30, lookback=48, lvl_a=0.5, lvl_b=0.618):
    """Retroceso de Fibonacci calculado sobre velas de `swing_min` minutos (por defecto M30).
    Swing = maximo/minimo de las ultimas `lookback` velas M30 ya cerradas (48 = 24 h).
    Compra si el swing fue alcista y el precio retrocede a la zona 50%-61,8% y rebota con
    vela alcista; vende en el caso contrario. Se necesita un rango minimo de 3 ATR."""
    base = int(round(d.index.to_series().diff().median().total_seconds() / 60))
    if base >= swing_min:
        return pd.Series(0, index=d.index)
    h = d.resample(f"{swing_min}min").agg({"high": "max", "low": "min"}).dropna()
    hi, lo = h.high.rolling(lookback).max(), h.low.rolling(lookback).min()
    i_hi = h.high.rolling(lookback).apply(np.argmax, raw=True)
    i_lo = h.low.rolling(lookback).apply(np.argmin, raw=True)
    leg = pd.DataFrame({"hi": hi, "lo": lo, "up": (i_lo < i_hi).astype(float)})
    leg = leg[hi.notna() & i_hi.notna()]
    leg.index = leg.index + pd.Timedelta(minutes=swing_min)      # disponible al cerrar la vela M30
    leg = leg.reset_index()
    leg.columns = ["ct", "hi", "lo", "up"]
    q = pd.DataFrame({"ct": d.index + pd.Timedelta(minutes=base)})
    m = pd.merge_asof(q, leg, on="ct", tolerance=pd.Timedelta(minutes=4 * swing_min))
    hv, lv, up = (pd.Series(m[k].values, index=d.index) for k in ("hi", "lo", "up"))
    rng = hv - lv
    big = rng > 3 * atr(d, 14)
    long_ = (up == 1) & big & (d.low <= hv - lvl_a * rng) & (d.close > hv - lvl_b * rng) & (d.close > d.open)
    short_ = (up == 0) & big & (d.high >= lv + lvl_a * rng) & (d.close < lv + lvl_b * rng) & (d.close < d.open)
    return sig(first(long_), first(short_))


STRATEGIES = {
    "01 Cruce EMA 9/21": s_ema_cross,
    "02 MACD": s_macd,
    "03 ADX + DI": s_adx_di,
    "04 Supertrend": s_supertrend,
    "05 Ichimoku Tenkan/Kijun": s_ichimoku,
    "06 RSI 30/70": s_rsi,
    "07 Bandas de Bollinger": s_bollinger,
    "08 Estocastico": s_stoch,
    "09 VWAP reversion": s_vwap,
    "10 Williams %R": s_williams,
    "11 Ruptura Donchian 20": s_donchian,
    "12 Canal de Keltner": s_keltner,
    "13 Ruptura por ATR": s_atr_breakout,
    "14 Heikin-Ashi": s_heikin,
    "15 Envolvente": s_engulfing,
    "16 CCI": s_cci,
    "17 Pico de volumen": s_volume_spike,
    "18 Momentum ROC": s_roc,
    "19 Alineacion EMAs 8/21/55": s_ema_align,
    "20 Pin bar": s_pinbar,
    "21 Fibonacci 50-61.8% (swing M30)": s_fibonacci,
}


# ---------------------------------------------------------------- filtro de tendencia
def _ns(idx):
    """Unifica la resolucion temporal (ms/us/ns): versiones nuevas de pandas la mezclan y merge_asof falla."""
    return idx.as_unit("ns") if hasattr(idx, "as_unit") else idx


def trend_series(d, rule, span=50, base_min=1, tol_min=30):
    """+1 / -1 / 0 segun precio vs EMA(span) en la temporalidad `rule`.
    Solo usa velas superiores ya CERRADAS (sin mirar al futuro)."""
    h = d.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["close"])
    t = np.sign(h.close - ema(h.close, span))
    avail = _ns(t.index + pd.Timedelta(rule))
    r = pd.DataFrame({"ct": avail, "trend": t.values})
    q = pd.DataFrame({"ct": _ns(d.index + pd.Timedelta(minutes=base_min))})
    out = pd.merge_asof(q, r, on="ct", tolerance=pd.Timedelta(minutes=tol_min))
    return pd.Series(out["trend"].values, index=d.index).fillna(0)


# ---------------------------------------------------------------- motor de backtest
def run_backtest(d, signal, long_ok, short_ok, rr=2.0, atr_mult=1.5,
                 fee=0.0004, slip=0.0001, max_hold=240, warmup=200):
    """Devuelve lista de (indice_vela_senal, resultado_en_R). Una sola posicion a la vez.
    Si en una misma vela se tocan stop y objetivo, se asume que salta el stop primero."""
    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    a = atr(d, 14).values
    s = signal.values
    lo_ok, sh_ok = long_ok.values, short_ok.values
    n = len(d)
    idx = np.flatnonzero(s != 0)
    idx = idx[(idx >= warmup) & (idx < n - 2)]
    res, busy_until = [], -1
    for i in idx:
        if i <= busy_until:
            continue
        direction = int(s[i])
        if (direction == 1 and not lo_ok[i]) or (direction == -1 and not sh_ok[i]):
            continue
        entry = o[i + 1]
        risk = atr_mult * a[i]
        if not np.isfinite(risk) or risk <= 0:
            continue
        stop = entry - direction * risk
        tp = entry + direction * rr * risk
        end = min(i + 1 + max_hold, n)
        hi, lo = h[i + 1:end], l[i + 1:end]
        if direction == 1:
            sl_hit, tp_hit = lo <= stop, hi >= tp
        else:
            sl_hit, tp_hit = hi >= stop, lo <= tp
        n_sl = int(sl_hit.argmax()) if sl_hit.any() else len(hi)
        n_tp = int(tp_hit.argmax()) if tp_hit.any() else len(hi)
        if n_sl == len(hi) and n_tp == len(hi):      # ni stop ni objetivo: cierre por tiempo
            k = end - 1
            r = direction * (c[k] - entry) / risk
        elif n_sl <= n_tp:
            k, r = i + 1 + n_sl, -1.0
        else:
            k, r = i + 1 + n_tp, rr
        cost = 2 * (fee + slip) * entry / risk       # comision + deslizamiento, ida y vuelta, en R
        res.append((i, r - cost))
        busy_until = k
    return res


def metrics(r):
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return dict(trades=0, win_pct=np.nan, exp_R=np.nan, profit_factor=np.nan, maxDD_R=np.nan)
    wins, losses = r[r > 0], r[r <= 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    eq = np.cumsum(r)
    dd = (np.maximum.accumulate(eq) - eq).max()
    return dict(trades=len(r), win_pct=100 * len(wins) / len(r), exp_R=r.mean(),
                profit_factor=pf, maxDD_R=dd)


# ---------------------------------------------------------------- datos
def load_csv(path):
    d = pd.read_csv(path)
    d.columns = [str(x).strip().lower() for x in d.columns]
    tcol = next((c for c in ("timestamp", "datetime", "date", "time") if c in d.columns), d.columns[0])
    if pd.api.types.is_numeric_dtype(d[tcol]):
        d[tcol] = pd.to_datetime(d[tcol], unit="ms", utc=True)
    else:
        d[tcol] = pd.to_datetime(d[tcol], utc=True)
    if "volume" not in d.columns:
        d["volume"] = 1.0
    d = d.set_index(tcol).sort_index()
    d.index = _ns(d.index)
    d = d[~d.index.duplicated()]
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def synthetic(n=150_000, seed=1, drift=0.0, vol=0.0007):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, vol, n) + drift * np.sin(np.arange(n) / 4000)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, vol * 0.57, (n, 2))) * close[:, None]
    high = np.maximum(open_, close) + wick[:, 0]
    low = np.minimum(open_, close) - wick[:, 1]
    vol = rng.lognormal(3, 0.6, n)
    idx = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="CSV con velas M1")
    ap.add_argument("--synthetic", action="store_true", help="usar datos inventados (solo para probar)")
    ap.add_argument("--bars", type=int, default=150_000, help="velas M1 inventadas")
    ap.add_argument("--seed", type=int, default=1, help="semilla de los datos inventados")
    ap.add_argument("--drift", type=float, default=0.0, help="tendencia lenta inventada (0 = aleatorio puro)")
    ap.add_argument("--tf", type=int, default=1, help="temporalidad de entrada en minutos (1, 5...)")
    ap.add_argument("--trends", default="5,10", help="temporalidades de tendencia en minutos, separadas por coma")
    ap.add_argument("--max-hold", type=int, default=0, help="velas maximas por operacion (0 = unas 4 horas)")
    ap.add_argument("--rr", type=float, default=2.0, help="ratio beneficio/riesgo (2 = 2:1)")
    ap.add_argument("--atr-mult", type=float, default=1.5, help="stop = ATR(14) x este valor")
    ap.add_argument("--ema", type=int, default=50, help="EMA para definir la tendencia")
    ap.add_argument("--fee", type=float, default=0.0004, help="comision por lado (0.0004 = 0.04%%)")
    ap.add_argument("--slip", type=float, default=0.0001, help="deslizamiento por lado")
    ap.add_argument("--min-trades", type=int, default=30, help="minimo de operaciones para fiarse del dato")
    ap.add_argument("--only", default="", help="probar solo estas estrategias, ej: 01,06,21")
    ap.add_argument("--exclude", default="", help="numeros de estrategias a omitir, ej: 06,17,20")
    ap.add_argument("--out", default="resultados.csv")
    args = ap.parse_args()

    if args.synthetic:
        d = synthetic(args.bars, args.seed, args.drift)
    elif args.csv:
        d = load_csv(args.csv)
    else:
        ap.error("indica --csv archivo.csv o --synthetic")
    tfs = [int(x) for x in args.trends.split(",")]
    if any(t <= args.tf or t % args.tf for t in tfs):
        ap.error("cada temporalidad de tendencia debe ser mayor que --tf y multiplo de ella")
    if args.tf > 1:
        d = d.resample(f"{args.tf}min").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["close"])
    print(f"{len(d):,} velas M{args.tf} de {d.index[0]} a {d.index[-1]}")
    print(f"Entrada en M{args.tf}; tendencia en " + " y ".join(f"M{t}" for t in tfs) + f" (EMA {args.ema})")

    ok_up, ok_down = pd.Series(True, index=d.index), pd.Series(True, index=d.index)
    for t in tfs:
        tr = trend_series(d, f"{t}min", args.ema, base_min=args.tf, tol_min=2 * max(tfs))
        ok_up &= tr == 1
        ok_down &= tr == -1
    up, down = ok_up, ok_down
    all_ok = pd.Series(True, index=d.index)
    max_hold = args.max_hold or max(10, 240 // args.tf)
    warmup = max(200, 2 * args.ema * max(tfs) // args.tf)
    kw = dict(rr=args.rr, atr_mult=args.atr_mult, fee=args.fee, slip=args.slip,
              max_hold=max_hold, warmup=warmup)
    split = int(len(d) * 0.7)
    be = 100 / (1 + args.rr)
    print(f"Con RR {args.rr:g}:1 el punto de equilibrio es {be:.1f}% de aciertos (sin contar costes).\n")

    rows = []
    only = {x.strip().zfill(2) for x in args.only.split(",") if x.strip()}
    excl = {x.strip().zfill(2) for x in args.exclude.split(",") if x.strip()}
    for name, fn in STRATEGIES.items():
        if name[:2] in excl or (only and name[:2] not in only):
            continue
        sg = fn(d)
        filt = run_backtest(d, sg, up, down, **kw)
        raw = run_backtest(d, sg, all_ok, all_ok, **kw)
        m = metrics([r for _, r in filt])
        m["exp_R_ultimo30%"] = metrics([r for i, r in filt if i >= split])["exp_R"]
        m["exp_R_sin_filtro"] = metrics([r for _, r in raw])["exp_R"]
        m["trades_sin_filtro"] = len(raw)
        m["estrategia"] = name
        rows.append(m)
        print(f"  {name}: {m['trades']} operaciones con filtro")

    df = pd.DataFrame(rows).set_index("estrategia")
    df = df[["trades", "win_pct", "exp_R", "profit_factor", "maxDD_R",
             "exp_R_ultimo30%", "exp_R_sin_filtro", "trades_sin_filtro"]]
    df = df.sort_values("exp_R", ascending=False)
    df.to_csv(args.out)
    print("\nOrdenadas por expectativa (R ganado por operacion, ya con costes):\n")
    print(df.round(3).to_string())
    few = df[df.trades < args.min_trades]
    if len(few):
        print(f"\nAviso: {len(few)} estrategias tienen menos de {args.min_trades} operaciones; "
              "su resultado no es fiable estadisticamente.")
    print(f"\nGuardado en {args.out}")


if __name__ == "__main__":
    main()
