"""
scan_once.py - one-shot sweep scan for cloud/cron use (GitHub Actions). Alerts go to Telegram.
Env: TG_TOKEN, TG_CHAT_ID (secrets), SYMBOLS (comma list), TF (5m/15m/30m/1h), TEST_MSG=1 to test Telegram.
Needs trade_ai.py, live.py, sweep.py in the same folder. NOT financial advice.
"""
import os
from datetime import datetime, timezone
import trade_ai as ta
import sweep
import live

SYMBOLS = os.getenv("SYMBOLS", "^NSEI,^NSEBANK,EURUSD=X,GBPUSD=X,USDJPY=X,USDINR=X").split(",")
TF = os.getenv("TF", "15m")
live.INTERVAL = TF


def main():
    if os.getenv("TEST_MSG"):
        live.alert("Sweep bot connected. Alerts will appear here."); return
    now = datetime.now(timezone.utc)
    for s in [x.strip() for x in SYMBOLS if x.strip()]:
        try:
            raw = live.fetch(s)
            if raw is None or len(raw) < 250:
                print(s, "not enough data"); continue
            df = ta.add_indicators(raw)
            i = len(df) - 1
            ts = df.index[i]
            ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
            age = (now - ts).total_seconds() / 60 - live.MINUTES[TF]  # minutes since candle closed
            d = sweep.detect(df, i)
            if d and age <= live.MINUTES[TF]:      # only a freshly closed candle
                live.alert(sweep.show(s, TF, d, ts))
            else:
                print(f"{s}: no fresh sweep (last candle closed {age:.0f} min ago)")
        except Exception as e:
            print(s, "error:", e)


if __name__ == "__main__":
    main()
