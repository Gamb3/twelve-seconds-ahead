"""Executed trades of the BTCUSDT perpetual on Bybit and Binance, aligned with the 250 ms order-book rows.

Sources: https://public.bybit.com/trading/BTCUSDT/ and https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/.
The row of time t gets the trades stamped in (t - 250 ms, t]. Binance's are shifted one row later, because in real use
they would take time to arrive.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .fi2010 import ROOT

DIR = ROOT / "data" / "trades"
STEP, DAY = 250, 86_400_000
BINS = DAY // STEP + 8  # the daily order-book files run about a second past midnight
COLUMNS = 6  # buy volume, sell volume and last price, on Bybit and then on Binance
DELAY = 1  # rows


def to_bins(ms, price, size, buy, bins=BINS):
    """Per bin: volume bought and sold by the active side, and the last price (NaN without trades). `ms` counts from
    midnight and is sorted."""
    i = -(-np.asarray(ms) // STEP).astype(np.int64)
    ok = (i >= 0) & (i < bins)
    i, price, size, buy = i[ok], np.asarray(price)[ok], np.asarray(size)[ok], np.asarray(buy)[ok]
    last = np.full(bins, np.nan)
    last[i] = price  # the last trade of a bin wins
    return np.stack([np.bincount(i, size * buy, bins), np.bincount(i, size * ~buy, bins), last], axis=1)


def _convert(day):
    import pandas as pd

    midnight = int(np.datetime64(day, "ms").astype(np.int64))
    b = pd.read_csv(DIR / "raw" / f"BTCUSDT{day}.csv.gz", usecols=["timestamp", "side", "size", "price"], engine="pyarrow")
    b = b.sort_values("timestamp", kind="stable")
    bybit = to_bins(b["timestamp"].to_numpy() * 1000 - midnight, b["price"].to_numpy(float), b["size"].to_numpy(float),
                    (b["side"] == "Buy").to_numpy(bool))
    with zipfile.ZipFile(DIR / "raw" / f"BTCUSDT-aggTrades-{day}.zip") as z, z.open(z.namelist()[0]) as f:
        a = pd.read_csv(f)
    a = a.sort_values("transact_time", kind="stable")
    sold = a["is_buyer_maker"].astype(str).str.lower().eq("true").to_numpy(bool)  # the buyer was waiting: a sale
    binance = to_bins(a["transact_time"].to_numpy(np.int64) - midnight, a["price"].to_numpy(float),
                      a["quantity"].to_numpy(float), ~sold)
    np.savez_compressed(DIR / f"{day}.npz", bybit=bybit, binance=binance)
    return day, len(b), len(a)


def convert(days, workers=8):
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(_convert, [d for d in days if not (DIR / f"{d}.npz").exists()])


def last_known(price, otherwise):
    """Carry the last price forward; before the first trade use `otherwise`."""
    i = np.where(np.isnan(price), -1, np.arange(len(price)))
    i = np.maximum.accumulate(i)
    return np.where(i >= 0, price[np.maximum(i, 0)], otherwise)


def trade_rows(day, ts, mid, data_dir=DIR):
    """The six columns for the rows at times `ts` (ms) of one day's file, with mid-prices `mid`."""
    row = (ts - int(np.datetime64(day, "ms").astype(np.int64))) // STEP
    out = []
    with np.load(data_dir / f"{day}.npz") as f:
        for name, delay in (("bybit", 0), ("binance", DELAY)):
            i, bins = np.maximum(row - delay, 0), f[name]
            price = last_known(bins[:, 2], np.nan)[i]
            out += [bins[i, 0], bins[i, 1], np.where(np.isnan(price), mid, price)]
    return np.stack(out, axis=1).astype(np.float32)


if __name__ == "__main__":
    from .bybit import MARKETS

    for line in convert([d for days in MARKETS[sys.argv[1]].split.values() for d in days], int(sys.argv[2])):
        print(*line, flush=True)
