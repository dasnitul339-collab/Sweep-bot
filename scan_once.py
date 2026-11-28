"""
scan_once.py - one-shot sweep scan for cloud/cron use (GitHub Actions). Alerts go to Telegram.
Two grades:  A = strict (cleaner)   B = looser (more signals, lower quality)
Env: TG_TOKEN, TG_CHAT_ID (secrets), SYMBOLS (comma list), TF (5m/15m/30m/1h),
     GRADES = "AB" (default, both) or "A" (strict only), TEST_MSG=1 to test Telegram.
Needs trade_ai.py, live.py, sweep.py in the same folder. NOT financial advice.
"""
import os
from datetime import datetime, timezone
import trade_ai as ta
import sweep
import live

SYMBOLS = os.getenv("SYMBOLS", "^NSEI,^BSESN,^NSEBANK").split(",")
TF = os.getenv("TF", "15m")
GRADES = os.getenv("GRADES", "AB").upper()
live.INTERVAL = TF

STRICT_P, STRICT_N = dict(sweep.P), ta.CFG["pivot_n"]
LOOSE_P = dict(tol_atr=0.4, min_pen=0.02, max_pen=2.0, wick_close=0.5, wick_size=0.25, min_rr=1.5)
LABEL = {"A": "A-GRADE (strict, cleaner)", "B": "B-GRADE (looser, lower quality - be selective)"}


def find_signal(raw):
    for grade in GRADES:
        sweep.P.clear(); sweep.P.update(STRICT_P); ta.CFG["pivot_n"] = STRICT_N
        if grade == "B":
            sweep.P.update(LOOSE_P); ta.CFG["pivot_n"] = 3
        df = ta.add_indicators(raw)
        i = len(df) - 1
        d = sweep.detect(df, i)
        if d:
            return grade, d, df, i
    return None, None, None, None


def main():
    if os.getenv("TEST_MSG"):
        live.alert("Sweep bot connected. Alerts will appear here."); return
    now = datetime.now(timezone.utc)
    for s in [x.strip() for x in SYMBOLS if x.strip()]:
        try:
            raw = live.fetch(s)
            if raw is None or len(raw) < 250:
                print(s, "not enough data"); continue
            grade, d, df, i = find_signal(raw)
            ts = raw.index[-1]
            ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
            age = (now - ts).total_seconds() / 60 - live.MINUTES[TF]  # minutes since candle closed
            if d and age <= live.MINUTES[TF]:      # only a freshly closed candle
                live.alert(f"{LABEL[grade]}\n" + sweep.show(s, TF, d, ts))
            else:
                print(f"{s}: no fresh sweep (last candle closed {age:.0f} min ago)")
        except Exception as e:
            print(s, "error:", e)


if __name__ == "__main__":
    main()

