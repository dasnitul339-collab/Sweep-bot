"""
live.py - Live scanner for Indian market + forex. Uses trade_ai.py (same folder).
Setup:   pip install yfinance pandas numpy requests
Run:     python live.py                      # uses WATCHLIST below
         python live.py "^NSEI" EURUSD=X     # custom symbols
Optional Telegram alerts: set env TG_TOKEN and TG_CHAT_ID.
NOT financial advice. Paper trade first.
"""
import os, sys, time
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf
import trade_ai as ta

WATCHLIST = ["^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS", "TCS.NS",   # India
             "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDINR=X"]                 # Forex
INTERVAL = "15m"          # 1m, 5m, 15m, 30m, 1h
PERIOD = {"1m": "5d", "5m": "30d", "15m": "55d", "30m": "55d", "1h": "180d"}
POLL_SEC = 60
MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}
last_alert = {}


def fetch(symbol):
    df = yf.download(symbol, period=PERIOD[INTERVAL], interval=INTERVAL,
                     auto_adjust=False, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):       # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    # Drop the still-forming candle so signals use CLOSED candles only
    now = datetime.now(timezone.utc)
    last_ts = df.index[-1]
    last_ts = last_ts.tz_convert("UTC") if last_ts.tzinfo else last_ts.tz_localize("UTC")
    if (now - last_ts).total_seconds() < MINUTES[INTERVAL] * 60:
        df = df.iloc[:-1]
    # Indices/forex have no real volume on Yahoo: neutralise volume logic
    if df.volume.sum() == 0:
        df["volume"] = 1.0
    return df


def alert(msg):
    print(msg)
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if tok and chat:
        try:
            import requests
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": msg}, timeout=10)
        except Exception as e:
            print("Telegram failed:", e)


def scan(symbol):
    raw = fetch(symbol)
    if raw is None or len(raw) < 250:
        print(f"{symbol}: not enough data"); return
    df = ta.add_indicators(raw)
    i = len(df) - 1
    plan = ta.make_plan(df, i)
    bar = df.index[i]
    if not plan:
        print(f"{symbol}: no setup | close {df.close.iloc[i]:.4f}"); return
    if last_alert.get(symbol) == (bar, plan["side"]):
        return  # already alerted for this candle
    last_alert[symbol] = (bar, plan["side"])
    dec = 2 if df.close.iloc[i] > 50 else 5
    alert(f"[{symbol}] {plan['side']} @ {plan['entry']:.{dec}f}\n"
          f"SL {plan['sl']:.{dec}f} | Target {plan['target']:.{dec}f} | "
          f"R:R {plan['rr']:.1f} | Score {plan['score']}\n"
          f"Candle: {bar}\nWhy: " + "; ".join(plan["reasons"]))


if __name__ == "__main__":
    symbols = sys.argv[1:] or WATCHLIST
    print(f"Scanning {symbols} on {INTERVAL} candles every {POLL_SEC}s. Ctrl+C to stop.")
    while True:
        for s in symbols:
            try:
                scan(s)
            except Exception as e:
                print(f"{s}: error {e}")
        time.sleep(POLL_SEC)
