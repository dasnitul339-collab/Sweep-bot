"""
trade_ai.py - Rule + score based trade plan generator with walk-forward backtest.
Usage:
  python trade_ai.py data.csv            # latest trade plan + backtest
  python trade_ai.py                     # demo with synthetic data
CSV columns: datetime, open, high, low, close, volume
Requires: pandas, numpy
NOT financial advice. Paper trade first.
"""
import sys
import numpy as np
import pandas as pd

CFG = dict(pivot_n=5, lookback=300, risk_pct=0.01, fee=0.0005,
           min_score=5, min_rr=1.5, atr_sl_min=1.0, atr_sl_max=3.0,
           capital=10_000.0, max_hold=60)


# ---------------- Indicators ----------------
def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    df = df.copy()
    for n in (20, 50, 200):
        df[f"ema{n}"] = df.close.ewm(span=n, adjust=False).mean()
    df["rsi"] = rsi(df.close)
    df["atr"] = atr(df)
    tp = (df.high + df.low + df.close) / 3
    day = df.index.normalize() if isinstance(df.index, pd.DatetimeIndex) else pd.Series(0, index=df.index)
    df["vwap"] = (tp * df.volume).groupby(day).cumsum() / df.volume.groupby(day).cumsum()
    df["vol_ma"] = df.volume.rolling(20).mean()
    n = CFG["pivot_n"]
    w = 2 * n + 1
    df["pivot_high"] = df.high == df.high.rolling(w, center=True).max()
    df["pivot_low"] = df.low == df.low.rolling(w, center=True).min()
    return df.dropna(subset=["ema50", "rsi", "atr", "vol_ma"])


# ---------------- Support / Resistance / Liquidity ----------------
def cluster(prices, tol):
    """Merge nearby prices into levels. count>=2 = 'liquidity pool' (equal highs/lows)."""
    levels = []
    for p in sorted(prices):
        if levels and abs(p - np.mean(levels[-1])) <= tol:
            levels[-1].append(p)
        else:
            levels.append([p])
    return [(float(np.mean(l)), len(l)) for l in levels]


def get_levels(df, i):
    """Levels using ONLY pivots confirmed by bar i (no lookahead)."""
    n, lb = CFG["pivot_n"], CFG["lookback"]
    lo = max(0, i - lb)
    hi_end = i - n  # pivot at j is confirmed at j+n
    seg = df.iloc[lo:hi_end + 1]
    highs = seg.high[seg.pivot_high].values
    lows = seg.low[seg.pivot_low].values
    tol = 0.5 * df.atr.iloc[i]
    allp = cluster(np.concatenate([highs, lows]), tol)
    price = df.close.iloc[i]
    sup = sorted([l for l in allp if l[0] < price], key=lambda x: -x[0])
    res = sorted([l for l in allp if l[0] > price], key=lambda x: x[0])
    return sup, res


# ---------------- Scoring ----------------
def score(df, i, sup, res, side):
    r, p = df.iloc[i], df.iloc[i - 1]
    s, why = 0, []
    sgn = 1 if side == "LONG" else -1
    if sgn * (r.close - r.ema50) > 0 and sgn * (r.ema20 - r.ema50) > 0:
        s += 2; why.append("trend aligned (EMA20/50)")
    if sgn * (r.close - r.vwap) > 0:
        s += 1; why.append("price on right side of VWAP")
    if side == "LONG" and 40 <= r.rsi <= 65 and r.rsi > p.rsi:
        s += 1; why.append(f"RSI {r.rsi:.0f} rising, not overbought")
    if side == "SHORT" and 35 <= r.rsi <= 60 and r.rsi < p.rsi:
        s += 1; why.append(f"RSI {r.rsi:.0f} falling, not oversold")
    if r.volume > 1.2 * r.vol_ma:
        s += 1; why.append("volume expansion")
    near = sup if side == "LONG" else res
    if near and abs(r.close - near[0][0]) <= 1.0 * r.atr:
        s += 2; why.append(f"at {'support' if side=='LONG' else 'resistance'} {near[0][0]:.2f}"
                           + (" (liquidity pool)" if near[0][1] >= 2 else ""))
    if sgn * (r.close - r.ema200) > 0:
        s += 1; why.append("with EMA200 bias")
    return s, why


# ---------------- Trade plan ----------------
def make_plan(df, i):
    r = df.iloc[i]
    sup, res = get_levels(df, i)
    best = None
    for side in ("LONG", "SHORT"):
        sc, why = score(df, i, sup, res, side)
        if sc >= CFG["min_score"] and (best is None or sc > best[1]):
            best = (side, sc, why)
    if not best:
        return None
    side, sc, why = best
    entry, a = r.close, r.atr
    if side == "LONG":
        base = sup[0][0] - 0.25 * a if sup else entry - 1.5 * a
        risk = np.clip(entry - base, CFG["atr_sl_min"] * a, CFG["atr_sl_max"] * a)
        sl = entry - risk
        tgt = res[0][0] if res else entry + 2 * risk
    else:
        base = res[0][0] + 0.25 * a if res else entry + 1.5 * a
        risk = np.clip(base - entry, CFG["atr_sl_min"] * a, CFG["atr_sl_max"] * a)
        sl = entry + risk
        tgt = sup[0][0] if sup else entry - 2 * risk
    rr = abs(tgt - entry) / risk
    if rr < CFG["min_rr"]:
        return None
    return dict(side=side, entry=entry, sl=sl, target=tgt, rr=rr, score=sc, reasons=why, risk=risk)


# ---------------- Backtest ----------------
def backtest(df):
    cap = CFG["capital"]; eq = [cap]; trades = []
    i = 250 if len(df) > 400 else 60
    while i < len(df) - 2:
        plan = make_plan(df, i)
        if not plan:
            i += 1; continue
        entry = df.open.iloc[i + 1]  # enter next bar open
        sgn = 1 if plan["side"] == "LONG" else -1
        sl = entry - sgn * plan["risk"]
        tgt = plan["target"] + (entry - plan["entry"])
        qty = cap * CFG["risk_pct"] / plan["risk"]
        exit_p, j = None, i + 1
        for j in range(i + 1, min(i + 1 + CFG["max_hold"], len(df))):
            h, l = df.high.iloc[j], df.low.iloc[j]
            hit_sl = l <= sl if sgn == 1 else h >= sl
            hit_tp = h >= tgt if sgn == 1 else l <= tgt
            if hit_sl: exit_p = sl; break   # SL first if both hit (conservative)
            if hit_tp: exit_p = tgt; break
        if exit_p is None:
            exit_p = df.close.iloc[j]
        pnl = sgn * (exit_p - entry) * qty - CFG["fee"] * qty * (entry + exit_p)
        cap += pnl; eq.append(cap)
        trades.append(pnl)
        i = j + 1
    t = np.array(trades)
    if len(t) == 0:
        return "No trades generated."
    eqa = np.array(eq); dd = (eqa / np.maximum.accumulate(eqa) - 1).min()
    gp, gl = t[t > 0].sum(), -t[t < 0].sum()
    return (f"Trades: {len(t)} | Win rate: {100*(t>0).mean():.1f}% | "
            f"Profit factor: {gp/gl if gl else float('inf'):.2f} | "
            f"Return: {100*(cap/CFG['capital']-1):.1f}% | Max drawdown: {100*dd:.1f}%")


# ---------------- Main ----------------
def demo_data(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0002, 0.004, n) + 0.002 * np.sin(np.arange(n) / 80)
    c = 100 * np.exp(np.cumsum(ret))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.003, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.003, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=rng.integers(1000, 5000, n)), index=idx)


def load(path):
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    tcol = next((c for c in ("datetime", "date", "time", "timestamp") if c in df.columns), None)
    if tcol:
        df.index = pd.to_datetime(df.pop(tcol))
    return df[["open", "high", "low", "close", "volume"]]


if __name__ == "__main__":
    df = add_indicators(load(sys.argv[1]) if len(sys.argv) > 1 else demo_data())
    plan = make_plan(df, len(df) - 1)
    print(f"\nLast close: {df.close.iloc[-1]:.2f}")
    if plan:
        print(f"{plan['side']} | Entry {plan['entry']:.2f} | SL {plan['sl']:.2f} | "
              f"Target {plan['target']:.2f} | R:R {plan['rr']:.1f} | Score {plan['score']}/8")
        print(" - " + "\n - ".join(plan["reasons"]))
    else:
        print("No high-quality setup right now. Waiting IS a position.")
    print("\nBacktest:", backtest(df))
