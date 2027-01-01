"""FI-2010 loading, stock-day detection and labels.

Facts about the released files (checked in tests/test_data.py):
- each file is a (149, N) text matrix: rows 0-39 are the 10-level book, the last 5 rows are labels;
- files are ordered stock by stock, and by day inside each stock;
- label classes are 1 = up, 2 = stationary, 3 = down. We use 0, 1, 2;
- rows are sampled every 10 events, so horizon k spans k / 10 rows;
- the label of row t mostly describes the move over rows t - k/10 .. t, which the input already shows.
  See `future_labels` for the version that only covers rows after t.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZONS = (10, 20, 30, 50, 100)
FILES = {
    "train": "Train_Dst_NoAuction_DecPre_CF_7.txt",
    "test7": "Test_Dst_NoAuction_DecPre_CF_7.txt",
    "test8": "Test_Dst_NoAuction_DecPre_CF_8.txt",
    "test9": "Test_Dst_NoAuction_DecPre_CF_9.txt",
}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "data" / "fi2010"


@dataclass(frozen=True)
class Book:
    """x: (N, 40) float32. y: (N, 5) int64 in {0, 1, 2}. segment, stock: (N,) ids of the stock-day and the stock."""

    x: np.ndarray
    y: np.ndarray
    segment: np.ndarray
    stock: np.ndarray


def mid_price(x):
    """Mid-price from features ordered ask price, ask size, bid price, bid size per level."""
    return (x[:, 0].astype(np.float64) + x[:, 2]) / 2


def _parse(args):
    src, dst = args
    with open(src) as f:
        lines = f.readlines()
    keep = lines[:40] + lines[-5:]
    m = np.array([np.array(line.split(), dtype=np.float64) for line in keep])
    np.savez(dst, x=m[:40].T.astype(np.float32), y=m[40:].T.astype(np.int64) - 1)


def convert(data_dir=DEFAULT_DIR):
    """Parse the text files once, in parallel, into .npz files."""
    data_dir = Path(data_dir)
    jobs = [(data_dir / "raw" / f, data_dir / f"{k}.npz") for k, f in FILES.items()]
    jobs = [j for j in jobs if not j[1].exists()]
    if jobs:
        with ProcessPoolExecutor(len(jobs)) as pool:
            list(pool.map(_parse, jobs))


def load_raw(name, data_dir=DEFAULT_DIR):
    path = Path(data_dir) / f"{name}.npz"
    if not path.exists():
        convert(data_dir)
    with np.load(path) as f:
        return f["x"], f["y"]


def levels_kept(x):
    """For each row but the last, how many of the 20 (price, size) levels of the next row it already shows."""
    levels = x.reshape(len(x), 20, 2)
    kept = np.zeros(len(x) - 1, dtype=int)
    for i in range(20):
        same_side = slice(i % 2, 20, 2)
        kept += (levels[1:, i, None] == levels[:-1, same_side]).all(-1).any(1)
    return kept


def load(name, data_dir=DEFAULT_DIR):
    """Load one file with its stock-days. A new day replaces the whole book; a new stock also moves the price > 5%."""
    x, y = load_raw(name, data_dir)
    mid = mid_price(x)
    new_day = levels_kept(x) <= 2
    new_stock = new_day & (np.abs(np.diff(mid) / mid[:-1]) > 0.05)
    return Book(x, y, np.r_[0, np.cumsum(new_day)], np.r_[0, np.cumsum(new_stock)])


def future_labels(book, k):
    """Labels for horizon k moved back k/10 rows, so row t is labelled only by what happens after it.

    k = 10 needs one extra row: its labels also depend on the move just before their window, which would
    otherwise be a past move. Rows whose label would come from another stock-day get -1.
    """
    h = max(k // 10, 2)
    y = np.full(len(book.y), -1, dtype=np.int64)
    same_day = book.segment[h:] == book.segment[:-h]
    y[:-h][same_day] = book.y[h:, HORIZONS.index(k)][same_day]
    return y


if __name__ == "__main__":
    convert()
    for name in FILES:
        x, y = load_raw(name)
        print(name, x.shape, y.shape, np.bincount(y[:, 4]) / len(y))
