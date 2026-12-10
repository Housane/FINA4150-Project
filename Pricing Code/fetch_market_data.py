"""Market data snapshot: Deribit ETH options and futures, Binance ETHUSDT spot and history, DVOL.

Author: D. Allen
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

DERIBIT = "https://www.deribit.com/api/v2/public/"
BINANCE = "https://api.binance.com/api/v3/"
DATA_DIR = Path(__file__).resolve().parent / "data"


def get(url, **params):
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def deribit(method, **params):
    return get(DERIBIT + method, **params)["result"]


def chain(kind, currency="ETH"):
    instruments = pd.DataFrame(deribit("get_instruments", currency=currency, kind=kind, expired="false"))
    books = pd.DataFrame(deribit("get_book_summary_by_currency", currency=currency, kind=kind))
    cols = ["instrument_name", "expiration_timestamp"]
    cols += ["strike", "option_type"] if kind == "option" else ["settlement_period"]
    return books.merge(instruments[cols], on="instrument_name", how="inner")


def daily_history(symbol="ETHUSDT", days=730):
    rows, end = [], None
    while len(rows) < days:
        params = {"symbol": symbol, "interval": "1d", "limit": 1000}
        if end is not None:
            params["endTime"] = end
        batch = get(BINANCE + "klines", **params)
        if not batch:
            break
        rows = batch + rows
        end = batch[0][0] - 1
        time.sleep(0.2)
    hist = pd.DataFrame([r[:6] for r in rows[-days:]], columns=["ts", "open", "high", "low", "close", "volume"])
    hist["date"] = pd.to_datetime(hist.ts, unit="ms", utc=True).dt.date
    return hist.drop(columns="ts").astype({c: float for c in ["open", "high", "low", "close", "volume"]})


def dvol_history(currency="ETH", days=365):
    end = int(time.time() * 1000)
    res = deribit("get_volatility_index_data", currency=currency, resolution="1D",
                  start_timestamp=end - days * 86_400_000, end_timestamp=end)
    dvol = pd.DataFrame(res["data"], columns=["ts", "open", "high", "low", "close"])
    dvol["date"] = pd.to_datetime(dvol.ts, unit="ms", utc=True).dt.date
    return dvol[["date", "close"]].rename(columns={"close": "dvol"})


def take_snapshot():
    now = datetime.now(timezone.utc)
    folder = DATA_DIR / now.strftime("%Y%m%d_%H%M")
    folder.mkdir(parents=True, exist_ok=True)

    book = get(BINANCE + "ticker/bookTicker", symbol="ETHUSDT")
    options, futures = chain("option"), chain("future")
    options.to_csv(folder / "options.csv", index=False)
    futures.to_csv(folder / "futures.csv", index=False)
    daily_history().to_csv(folder / "eth_daily.csv", index=False)
    dvol_history().to_csv(folder / "dvol.csv", index=False)

    meta = {
        "snapshot_utc": now.isoformat(),
        "snapshot_ms": int(now.timestamp() * 1000),
        "deribit_index_usd": deribit("get_index_price", index_name="eth_usd")["index_price"],
        "binance_spot_usdt": (float(book["bidPrice"]) + float(book["askPrice"])) / 2,
        "n_options": len(options),
        "n_futures": len(futures),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved snapshot to {folder}")
    return folder


def latest_snapshot():
    folders = sorted(p for p in DATA_DIR.glob("*") if (p / "meta.json").exists())
    if not folders:
        raise FileNotFoundError("no snapshot yet, run fetch_market_data.py first")
    return folders[-1]


if __name__ == "__main__":
    take_snapshot()
