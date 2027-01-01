"""Download the public raw data of one dataset. Finished files are skipped and interrupted ones resume, so just rerun it.

python scripts/download.py fi2010                          56 MB
python scripts/download.py BTCUSDT|BTC60|SOLUSDT           order books, 200-300 MB per Bitcoin day
python scripts/download.py BTC60 --trades                  executed trades on Bybit and Binance
"""

import argparse
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import lob  # noqa: F401  (must come before torch)
from lob.data.bybit import MARKETS
from lob.data.fi2010 import DEFAULT_DIR
from lob.data.trades import DIR as TRADES

FI2010 = ("https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/"
          "master/data/data.zip")
BOOKS = "https://quote-saver.bycsi.com/orderbook/linear/{s}/{d}_{s}_ob200.data.zip"
BYBIT = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
BINANCE = "https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip"


def get(url, path, tries=8):
    """Fetch `url` into `path`, going on from a partial file. The file gets its name only once its size is right."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
        size = int(r.headers["Content-Length"])
    for _ in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            part.rename(path)
            print("done", path.name, flush=True)
            return
        if have > size:
            part.unlink()
            have = 0
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(request, timeout=30) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
        except (OSError, urllib.error.URLError) as e:
            print("retrying", path.name, e, flush=True)
    raise SystemExit(f"{path.name} is incomplete; run the same command again")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["fi2010", *MARKETS])
    parser.add_argument("--trades", action="store_true", help="executed trades instead of order books (Bitcoin only)")
    args = parser.parse_args()
    if args.dataset == "fi2010":
        get(FI2010, DEFAULT_DIR / "data.zip")
        with zipfile.ZipFile(DEFAULT_DIR / "data.zip") as z:
            z.extractall(DEFAULT_DIR / "raw")
    else:
        market = MARKETS[args.dataset]
        days, s = [d for part in market.split.values() for d in part], market.symbol
        if args.trades:
            jobs = [(u.format(s=s, d=d), TRADES / "raw" / u.format(s=s, d=d).split("/")[-1]) for u in (BYBIT, BINANCE) for d in days]
        else:
            jobs = [(u := BOOKS.format(s=s, d=d), market.dir / "raw" / u.split("/")[-1]) for d in days]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda job: get(*job), jobs))
