"""Historical intraday bars for the strategy lab: Yahoo 5-minute (last 60 days) and 1-hour (last 2 years)
for every Nifty 500 / F&O stock and the main indices, cached on disk. Plain polite requests, one symbol
at a time; on HTTP 429 we wait, we do not work around it."""
import csv
import datetime as dt
import io
import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sm import market as M          # noqa: E402
from sm import safe                 # noqa: E402
from sm import store                # noqa: E402

ROOT = M.DATA / "bars"
INDICES = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN", "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
           "MIDCPNIFTY": "NIFTY_MID_SELECT.NS", "NIFTYIT": "^CNXIT", "NIFTYAUTO": "^CNXAUTO", "NIFTYPHARMA": "^CNXPHARMA",
           "NIFTYMETAL": "^CNXMETAL", "NIFTYFMCG": "^CNXFMCG", "NIFTYREALTY": "^CNXREALTY", "NIFTYENERGY": "^CNXENERGY",
           "NIFTYPSUBANK": "^CNXPSUBANK", "NIFTYINFRA": "^CNXINFRA", "NIFTYMIDCAP": "NIFTY_MIDCAP_100.NS", "INDIAVIX": "^INDIAVIX"}
STOCKS = M.DATA / "nifty500.json"       # the last good list, saved by the dashboard
OPEN, DONE = 555, 945                    # 09:15, and 15:45 when the day's last prices are in (minutes)
RANGE = {"5m": "60d", "60m": "730d", "1d": "5y"}


def yahoo(sym):
    return INDICES.get(sym, sym + ".NS")


def universe():
    """Nifty 500 plus every F&O stock (NSE's own lists)."""
    try:
        b = M.get("https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv").decode()
        syms = {r["Symbol"] for r in csv.DictReader(io.StringIO(b))}
    except Exception:                    # NSE did not answer: the list saved last time, if there is one
        if not STOCKS.exists():
            raise
        syms = set(json.loads(STOCKS.read_text()))
    try:
        q = urllib.parse.quote("SECURITIES IN F&O")
        rows = M.get_json(f"https://www.nseindia.com/api/NextApi/apiClient/marketWatchApi?functionName=getIndicesData&symbol={q}")["data"]["data"]
        syms |= {r["symbol"] for r in rows if r.get("series") == "EQ"}
    except Exception:
        pass
    return sorted(syms)


def download(sym, tf):
    y = urllib.parse.quote(yahoo(sym))
    d = M.get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{y}?interval={tf}&range={RANGE[tf]}", 30)["chart"]["result"][0]
    o = d["indicators"]["quote"][0]
    df = pd.DataFrame({k: o[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert(M.IST)).dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0)
    if tf == "1d":
        return finished(clean(df, tf))
    t = df.index.hour * 60 + df.index.minute
    return clean(df[(t >= 555) & (t < 930)], tf)           # regular session only


def clean(df, tf):
    """One row per bar. Yahoo adds a row stamped with the last trade's own time for the bar in progress: in a
    daily file that is a second row for the same day, in an intraday file a bar that does not exist."""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if tf != "1d":
        return df[np.asarray((df.index.second == 0) & (df.index.minute % (1 if tf == "1m" else 5) == 0))]
    day = pd.Series(df.index.date)
    if not day.duplicated().any():
        return df
    # the finished bar is stamped 09:15; without one, the latest reading of the day
    full = np.asarray(df.index.hour * 60 + df.index.minute == OPEN)
    order = pd.DataFrame({"day": day, "full": full, "i": range(len(df))}).sort_values(["day", "full", "i"])
    return df.iloc[sorted(order.groupby("day")["i"].last())]


def finished(df, now=None):
    """Daily bars without today's while the market is still trading: a half-finished day is not a close."""
    now = now or M.now_ist()
    if now.hour * 60 + now.minute >= DONE:
        return df
    return df[np.asarray([d < now.date() for d in df.index.date], bool)]


def last_close(now=None):
    """When the most recent weekday's prices were complete (15:45 IST), as a clock time."""
    now = now or M.now_ist()
    t = now.replace(hour=DONE // 60, minute=DONE % 60, second=0, microsecond=0)
    while t > now or t.weekday() > 4:
        t -= dt.timedelta(days=1)
    return t.timestamp()


def stale(p, hours):
    """Is it time to download this file again? Always when the market has closed since it was saved."""
    if not p.exists():
        return True
    at = p.stat().st_mtime
    return time.time() - at > hours * 3600 or at < last_close()


def path(sym, tf):
    return safe.symbol_file(ROOT / tf, sym, store.EXT)


def symbols(tf):
    """Every symbol with saved bars of this size."""
    return sorted(p.name[:-len(store.EXT)] for p in (ROOT / tf).glob("*" + store.EXT) if not p.name.startswith("."))


def save(sym, tf, df):
    """Merge with what is already on disk so the history keeps growing day after day."""
    p = path(sym, tf)
    old = store.load_or_none(p)
    if old is not None and len(old):
        if tf == "1d" and len(df):           # a day that was downloaded again replaces what was saved for it
            again = set(df.index.date)
            old = old[np.asarray([d not in again for d in old.index.date], bool)]
        df = pd.concat([old, df]) if len(df) else old
    store.save(clean(df, tf), p)


def load(sym, tf):
    d = store.load_or_none(path(sym, tf))
    return None if d is None else clean(d, tf)


def fetch_all(syms, tfs=("5m", "60m", "1d"), fresh_hours=6, log=print):
    done = 0
    for i, s in enumerate(syms):
        for tf in tfs:
            p = path(s, tf)
            if not stale(p, fresh_hours):
                continue
            for attempt in range(4):
                try:
                    save(s, tf, download(s, tf))
                    done += 1
                    break
                except Exception as e:
                    if "429" in str(e):
                        log(f"429 from Yahoo, waiting 90s ({s} {tf})")
                        time.sleep(90)
                        continue
                    log(f"skip {s} {tf}: {str(e)[:80]}")
                    break
            time.sleep(0.4)
        if i % 25 == 0:
            log(f"{i}/{len(syms)} symbols, {done} files")
    log(f"done: {done} files")


if __name__ == "__main__":
    syms = list(INDICES) + universe()
    print(len(syms), "symbols", flush=True)
    fetch_all(syms, log=lambda m: print(m, flush=True))
