"""Bybit perpetual order books (BTCUSDT, SOLUSDT): rebuild from the public daily files, labels and windows.

Source: https://quote-saver.bycsi.com/orderbook/linear/<symbol>/<day>_<symbol>_ob200.data.zip. Each file is one 200-level
snapshot followed by an update about every 100 ms. We sample the top 10 levels every 250 ms (BTC) or 1 s (SOL, which is
used for horizons of minutes): the row of time t is the book after the last message stamped at or before t.

Split by date: BTC 14 training, 3 validation and 4 test days; SOL 54, 10 and 12; "BTC60" 60, 7 and 7. Horizons count rows, so k = 10, 50, 100
is 2.5, 12.5 and 25 s for BTC. The label compares the mean mid-price of rows t+k-4 .. t+k with the mid-price of row t, so unlike FI-2010's it
contains no past move, and its smoothing window (5 rows) does not grow with the horizon.
"""

import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .fi2010 import ROOT
from .trades import trade_rows
from .windows import WINDOW, Windows, window_ends

DIR = ROOT / "data" / "bybit"
DAYS = [str(date(2026, 11, 30) + timedelta(i)) for i in range(21)]
SPLIT = {"train": DAYS[:14], "val": DAYS[14:17], "test": DAYS[17:]}
STRIDE = {"train": 4, "val": 32, "test": 4}  # neighbouring windows are almost the same sample
STEP, MAX_AGE = 250, 1000  # ms between rows; a book older than MAX_AGE is not used and starts a new segment
TICK, LEVELS, SMOOTH = 0.1, 10, 5


@dataclass(frozen=True)
class Market:
    symbol: str
    dir: Path
    tick: float
    step: int
    split: dict
    stride: dict


_BTC = [str(date(2026, 10, 19) + timedelta(i)) for i in range(74)]
_SOL = [str(date(2026, 10, 17) + timedelta(i)) for i in range(76)]
MARKETS = {
    "BTCUSDT": Market("BTCUSDT", DIR, TICK, STEP, SPLIT, STRIDE),
    # Phase 5d: more days, and a test week that no earlier model or choice has touched
    "BTC60": Market("BTCUSDT", DIR, TICK, STEP, {"train": _BTC[:60], "val": _BTC[60:67], "test": _BTC[67:]},
                    {"train": 8, "val": 64, "test": 8}),
    # Older days that no model has seen, for scripts/evaluate/longer.py
    "BTC_OLDER": Market("BTCUSDT", DIR, TICK, STEP, {"test": [str(date(2026, 8, 20) + timedelta(i)) for i in range(60)]}, {"test": 4}),
    "SOLUSDT": Market("SOLUSDT", ROOT / "data" / "bybit_sol", 0.01, 1000,
                      {"train": _SOL[:54], "val": _SOL[54:64], "test": _SOL[64:]}, {"train": 4, "val": 32, "test": 8}),
}


def rebuild(lines, step=STEP, levels=LEVELS, tick=TICK):
    """Replay messages (an iterable of JSON lines). Returns arrays ts (ms), x (rows, 4 * levels), segment, and counts of
    anything unusual. A missing update, a new snapshot or a stale book starts a new segment."""
    import orjson

    bids, asks = {}, {}
    ts, rows, segments = [], [], []
    info = {"messages": 0, "snapshots": 0, "missing_updates": 0, "stale_gaps": 0, "crossed": 0, "thin": 0}
    segment, last_u, last_ts, grid, usable = 0, None, None, None, False

    def emit(until):
        """Write the rows of all grid times before `until` with the current book."""
        nonlocal grid
        if not usable:
            grid = max(grid, -(-until // step) * step)
            return
        a = b = None
        while grid < until:
            if grid - last_ts > MAX_AGE:
                grid = -(-until // step) * step
                return
            if a is None:
                a, b = sorted(asks)[:levels], sorted(bids, reverse=True)[:levels]
                if len(a) < levels or len(b) < levels:
                    info["thin"] += 1
                    grid = -(-until // step) * step
                    return
                info["crossed"] += a[0] <= b[0]
                row = [v for p, q in zip(a, b) for v in (p * tick, asks[p], q * tick, bids[q])]
            ts.append(grid)
            rows.append(row)
            segments.append(segment)
            grid += step

    for line in lines:
        m = orjson.loads(line)
        d, now = m["data"], m["ts"]
        info["messages"] += 1
        if grid is None:
            grid = -(-now // step) * step
        emit(now)
        if last_ts is not None and now - last_ts > MAX_AGE:
            info["stale_gaps"] += 1
            segment += 1
        if m["type"] == "snapshot":
            info["snapshots"] += 1
            segment += usable
            bids.clear()
            asks.clear()
            usable = True
        elif last_u is not None and d["u"] != last_u + 1:
            info["missing_updates"] += 1
            segment += usable
            usable = False  # until the next snapshot
        for side, book in ((d["b"], bids), (d["a"], asks)):
            for price, size in side:
                p, s = round(float(price) / tick), float(size)
                if s:
                    book[p] = s
                else:
                    book.pop(p, None)
        last_u, last_ts = d["u"], now
    if last_ts is not None:
        emit(last_ts + 1)
    return {"ts": np.array(ts, np.int64), "x": np.array(rows, np.float32).reshape(-1, 4 * levels),
            "segment": np.array(segments, np.int64), "info": info}


def _convert(day, market):
    src = market.dir / "raw" / f"{day}_{market.symbol}_ob200.data.zip"
    with zipfile.ZipFile(src) as z, z.open(z.namelist()[0]) as f:
        r = rebuild(f, market.step, tick=market.tick)
    np.savez(market.dir / f"{day}.npz", ts=r["ts"], x=r["x"], segment=r["segment"])
    return day, len(r["ts"]), int(r["segment"].max()) + 1, r["info"]


def convert(symbol="BTCUSDT", workers=21):
    market = MARKETS[symbol]
    todo = [d for days in market.split.values() for d in days if not (market.dir / f"{d}.npz").exists()]
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(partial(_convert, market=market), todo)


def half_ticks(x, tick=TICK):
    """Mid-price in half ticks, exact integers (float32 prices carry rounding noise)."""
    return np.rint((x[:, 0].astype(np.float64) + x[:, 2]) / tick)


def moves(mid, segment, k, smooth=SMOOTH):
    """Relative change from the mid-price of row t to the mean mid-price of rows t+k-smooth+1 .. t+k; NaN where those
    rows are not in the same segment."""
    out = np.full(len(mid), np.nan)
    if len(mid) > k:
        total = np.r_[0.0, np.cumsum(mid)]
        end = np.arange(k, len(mid))
        out[:-k] = (total[end + 1] - total[end + 1 - smooth]) / smooth / mid[:-k] - 1
        out[:-k][segment[k:] != segment[:-k]] = np.nan
    return out


def load_days(days, data_dir=DIR, trades=None):
    """x, ts and a segment id that also changes at midnight. `trades` is the folder of the trade columns to append."""
    x, ts, segment, offset = [], [], [], 0
    for day in days:
        with np.load(Path(data_dir) / f"{day}.npz") as f:
            book = f["x"]
            if trades:
                mid = (book[:, 0].astype(np.float64) + book[:, 2]) / 2
                book = np.concatenate([book, trade_rows(day, f["ts"], mid, Path(trades))], axis=1)
            x.append(book), ts.append(f["ts"]), segment.append(f["segment"] + offset)
        offset = segment[-1][-1] + 1
    return np.concatenate(x), np.concatenate(ts), np.concatenate(segment)


def classes(move, threshold):
    return np.where(np.isnan(move), -1, np.where(move > threshold, 0, np.where(move < -threshold, 2, 1)))


def bybit_windows(ks, parts=("train", "val"), device="cpu", data_dir=None, split=None, stride=None, skip=(),
                  symbol="BTCUSDT", every=1, trades=None):
    """Windows per part with one label column per horizon in `ks`, and the thresholds.

    Each threshold is the value that puts a third of the training samples in the stationary class. `segment` of the
    windows is the hour, the unit the bootstrap resamples. Training days in `skip` give no windows, but still count
    for the thresholds, so that runs with and without them predict the same labels. A window is 100 rows that lie
    `every` rows apart, so a larger value looks further back in less detail. `trades` is the folder with the trade bins
    to append to every row, see trades.py.
    """
    market = MARKETS[symbol]
    data_dir, split, stride = data_dir or market.dir, split or market.split, stride or market.stride
    out, thresholds = {}, None
    for part in ("train", *(p for p in parts if p != "train")):
        use = [d for d in split[part] if part != "train" or d not in skip]
        x, ts, segment = load_days(split[part], data_dir, trades if len(use) == len(split[part]) else None)
        mid = half_ticks(x, market.tick)
        m = [moves(mid, segment, k) for k in ks]
        if thresholds is None:
            thresholds = [float(np.nanquantile(np.abs(v), 1 / 3)) for v in m]
        if part not in parts:
            continue
        if len(use) < len(split[part]):
            x, ts, segment = load_days(use, data_dir, trades)
            mid = half_ticks(x, market.tick)
            m = [moves(mid, segment, k) for k in ks]
        y = np.stack([classes(v, t) for v, t in zip(m, thresholds)], axis=1)
        ends = window_ends(segment, (y >= 0).any(1), (WINDOW - 1) * every + 1)[:: stride[part]]
        # x stays in main memory: a gigabyte per run would not leave room on the GPU for many runs at once
        out[part] = Windows(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ends), ts[ends] // 3_600_000,
                            deliver=device, every=every)
    return out, thresholds


if __name__ == "__main__":
    for day, n, segments, info in convert(*sys.argv[1:2], *map(int, sys.argv[2:3])):
        print(day, f"{n} rows, {segments} segment(s)", info, flush=True)
