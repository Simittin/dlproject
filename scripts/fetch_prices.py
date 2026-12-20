"""Daily prices of the 95 tracked stocks and the BIST 100 index from Yahoo Finance's public chart API.

  python scripts/fetch_prices.py --out data/prices --start 2022-12-01

Writes <CODE>.IS.parquet per symbol (index: date; columns: open, high, low, close, adj_close, volume),
the input of scripts/price_validation.py. Standard library + pandas only.
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from common import STOCKS  # noqa: E402

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"


def fetch(sym, start, end):
    url = URL.format(sym=sym, p1=int(start.timestamp()), p2=int(end.timestamp()))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    result = (data.get("chart") or {}).get("result")
    if not result:
        raise RuntimeError((data.get("chart") or {}).get("error"))
    r = result[0]
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("Europe/Istanbul").tz_localize(None).normalize()
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                       "adj_close": adj, "volume": q["volume"]}, index=idx.rename("date"))
    return df[~df.index.duplicated(keep="last")].dropna(subset=["close"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/prices")
    ap.add_argument("--start", default="2022-12-01")
    ap.add_argument("--end", default=None, help="default: now")
    args = ap.parse_args()
    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) if args.end else datetime.now(timezone.utc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for code in list(STOCKS) + ["XU100"]:
        sym = f"{code}.IS"
        for attempt in range(3):
            try:
                df = fetch(sym, start, end)
                df.to_parquet(out / f"{sym}.parquet")
                print(f"{sym}: {len(df)} days {df.index.min().date()} .. {df.index.max().date()}", flush=True)
                break
            except Exception as e:  # network hiccup or unknown symbol
                if attempt == 2:
                    failed.append(sym)
                    print(f"{sym}: FAILED ({e})", flush=True)
                time.sleep(2 * (attempt + 1))
        time.sleep(0.5)
    print(f"done, failed: {failed}")


if __name__ == "__main__":
    main()
