"""
sweep.py - Liquidity sweep / trap reversal detector (needs trade_ai.py, live.py in same folder).

Logic (your style):
  1. Find liquidity pools = swing highs/lows (equal highs/lows = stronger pool).
  2. A candle wicks BEYOND the pool (stop hunt) but CLOSES back inside -> trap.
  3. Enter in the reversal direction. SL beyond the sweep wick / previous candle.
  4. Target = next opposite liquidity pool (min R:R 2), else fixed 2R.

Usage:
  python sweep.py backtest data.csv          # R-multiple backtest on your csv
  python sweep.py backtest --demo            # offline test
  python sweep.py live "^NSEI" EURUSD=X --tf 15m     # live alerts (yfinance)
NOT financial advice.
"""
import sys, time, argparse
import numpy as np
import pandas as pd
import trade_ai as ta

P = dict(tol_atr=0.3, min_pen=0.05, max_pen=1.5, wick_close=0.6, wick_size=0.4,
         sl_buf=0.1, min_rr=2.0, min_risk=0.3, max_risk=3.0, fee=0.0005, hold=60)


def pools(df, i, kind, tol):
    n, lb = ta.CFG["pivot_n"], ta.CFG["lookback"]
    seg = df.iloc[max(0, i - lb): i - n + 1]
    pr = seg.low[seg.pivot_low].values if kind == "low" else seg.high[seg.pivot_high].values
    out = []
    for p in sorted(pr):
        if out and p - out[-1][-1] <= tol: out[-1].append(p)
        else: out.append([p])
    return [(min(g), max(g), len(g)) for g in out]  # (min price, max price, touches)


def detect(df, i):
    r, a = df.iloc[i], df.atr.iloc[i]
    rng = r.high - r.low
    if rng <= 0 or i < 10: return None
    real_vol = df.volume.iloc[max(0, i - 50):i].nunique() > 1
    best = None
    for sg, side in ((1, "LONG"), (-1, "SHORT")):
        cand = pools(df, i, "low" if sg == 1 else "high", P["tol_atr"] * a)
        for lo_, hi_, cnt in cand:
            lvl = lo_ if sg == 1 else hi_
            pen = (lvl - r.low) if sg == 1 else (r.high - lvl)
            if not (P["min_pen"] * a <= pen <= P["max_pen"] * a): continue
            if sg * (r.close - lvl) <= 0: continue                       # must close back inside
            if not all(sg * (df.close.iloc[i - 3:i] - lvl) > 0): continue  # wasn't already broken
            close_pos = (r.close - r.low) / rng if sg == 1 else (r.high - r.close) / rng
            wick = (min(r.open, r.close) - r.low) / rng if sg == 1 else (r.high - max(r.open, r.close)) / rng
            if close_pos < P["wick_close"] or wick < P["wick_size"]: continue
            entry = r.close
            sl = (min(r.low, df.low.iloc[i - 1]) - P["sl_buf"] * a) if sg == 1 else \
                 (max(r.high, df.high.iloc[i - 1]) + P["sl_buf"] * a)
            risk = sg * (entry - sl)
            if not (P["min_risk"] * a <= risk <= P["max_risk"] * a): continue
            opp = pools(df, i, "high" if sg == 1 else "low", P["tol_atr"] * a)
            opp = sorted([(p[0] if sg == 1 else p[1], p[2]) for p in opp if sg * ((p[0] if sg == 1 else p[1]) - entry) > 0],
                         key=lambda x: sg * x[0])
            tgt, tkind = entry + sg * 2 * risk, "fixed 2R (no pool far enough)"
            for px, c in opp:
                if sg * (px - entry) / risk >= P["min_rr"]:
                    tgt, tkind = px, ("liquidity pool" if c >= 2 else "swing level"); break
            sc, notes = 0, [f"swept {'low' if sg==1 else 'high'} {lvl:.4f} by {pen/a:.2f} ATR, closed back inside"]
            if cnt >= 2: sc += 2; notes.append(f"equal {'lows' if sg==1 else 'highs'} pool ({cnt} touches)")
            if close_pos >= 0.75: sc += 1; notes.append("strong rejection close")
            if sg * (r.close - r.ema50) > 0: sc += 1; notes.append("with EMA50 trend")
            if real_vol and r.volume > 1.3 * r.vol_ma: sc += 1; notes.append("volume spike on sweep")
            d = dict(side=side, sg=sg, entry=entry, sl=sl, target=tgt, risk=risk, score=sc,
                     rr=sg * (tgt - entry) / risk, tkind=tkind, notes=notes, touches=cnt)
            if best is None or (cnt, sc) > (best["touches"], best["score"]): best = d
    return best


def backtest(df, min_score=0):
    R, meta, i = [], [], 250 if len(df) > 400 else 60
    while i < len(df) - 2:
        d = detect(df, i)
        if not d or d["score"] < min_score: i += 1; continue
        sg, e = d["sg"], df.open.iloc[i + 1]
        risk = sg * (e - d["sl"])
        if risk <= 0 or sg * (d["target"] - e) <= 0: i += 1; continue
        ex, j = None, i + 1
        for j in range(i + 1, min(i + 1 + P["hold"], len(df))):
            hit_sl = df.low.iloc[j] <= d["sl"] if sg == 1 else df.high.iloc[j] >= d["sl"]
            hit_tp = df.high.iloc[j] >= d["target"] if sg == 1 else df.low.iloc[j] <= d["target"]
            if hit_sl: ex = d["sl"]; break      # SL first if both in one bar
            if hit_tp: ex = d["target"]; break
        if ex is None: ex = df.close.iloc[j]
        R.append(sg * (ex - e) / risk - P["fee"] * 2 * e / risk)
        meta.append((d["touches"], d["score"]))
        i = j + 1
    return np.array(R), np.array(meta)


def report(R, meta, label=""):
    if len(R) == 0: print(f"{label}no trades"); return
    gp, gl = R[R > 0].sum(), -R[R < 0].sum()
    eq = np.cumsum(R); dd = (eq - np.maximum.accumulate(eq)).min()
    print(f"{label}Trades {len(R)} | Win {100*(R>0).mean():.0f}% | Avg {R.mean():+.2f}R | "
          f"Total {R.sum():+.1f}R | PF {gp/gl if gl else float('inf'):.2f} | MaxDD {dd:.1f}R")


def run_backtest(df):
    R, m = backtest(df)
    report(R, m, "All sweeps:        ")
    if len(R):
        for lab, mask in (("Equal-level pools:  ", m[:, 0] >= 2), ("Single swing level: ", m[:, 0] < 2),
                          ("Score >= 3:         ", m[:, 1] >= 3)):
            report(R[mask], m[mask], lab)


def show(sym, tf, d, bar):
    dec = 2 if d["entry"] > 50 else 5
    return (f"[{sym} {tf}] SWEEP {d['side']} @ {d['entry']:.{dec}f}\n"
            f"SL {d['sl']:.{dec}f} | Target {d['target']:.{dec}f} ({d['tkind']}) | "
            f"R:R {d['rr']:.1f} | Score {d['score']}/5\nCandle {bar}\n- " + "\n- ".join(d["notes"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "live"])
    ap.add_argument("items", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--tf", default="15m")
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    if a.mode == "backtest":
        raw = ta.demo_data() if a.demo else ta.load(a.items[0])
        run_backtest(ta.add_indicators(raw)); return
    import live  # lazy: needs yfinance
    live.INTERVAL = a.tf
    seen = {}
    print(f"Scanning {a.items} for sweeps on {a.tf}. Ctrl+C to stop.")
    while True:
        for s in a.items:
            try:
                raw = live.fetch(s)
                if raw is None or len(raw) < 250: print(s, "not enough data"); continue
                df = ta.add_indicators(raw); i = len(df) - 1
                d = detect(df, i)
                if d and seen.get(s) != df.index[i]:
                    seen[s] = df.index[i]; live.alert(show(s, a.tf, d, df.index[i]))
                elif not d: print(f"{s}: no sweep")
            except Exception as e:
                print(s, "error", e)
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
