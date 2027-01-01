"""How far ahead does the live page's 12.5-second model see, and does averaging its lean over time help?

python scripts/evaluate/longer.py

Lean: the chance of up minus the chance of down, read once per second, average of the five models. It is compared with the
price move in later stretches of time by rank correlation, over 75 days that the models never saw (20 August-18 October and
17-31 December 2026). Intervals resample whole days. Needs the order books of BTC_OLDER and BTC60, and a GPU.
The leans are kept in results/longer/, one file per day. The correlations go to results/longer.json for figures.py.
"""

import json
from pathlib import Path

import lob  # noqa: F401  (must come before torch)
import numpy as np
import torch
from scipy.signal import lfilter
from scipy.stats import rankdata

from lob.data.bybit import MARKETS, load_days
from lob.data.windows import WINDOW
from lob.live.engine import Models

DAYS = MARKETS["BTC_OLDER"].split["test"] + [d for d in MARKETS["BTC60"].split["val"] + MARKETS["BTC60"].split["test"] if d > "2026-12-16"]
SPANS = ((1, 13), (13, 61), (61, 301), (301, 901))  # seconds after the signal
HALF, EVERY = 10, 10  # half-life of the average in seconds; every 10th second is scored
OUT = Path("results/longer")


def leans(x, segment, nets, size=4096):
    """One lean per second (every fourth row), NaN where the last 100 rows are not in one piece."""
    row = np.arange(0, len(x), 4)
    full = (row >= WINDOW - 1) & (segment[row] == segment[np.maximum(row - WINDOW + 1, 0)])
    out, back, x, use = np.full(len(row), np.nan), torch.arange(1 - WINDOW, 1), torch.from_numpy(x), torch.from_numpy(row[full])
    with torch.no_grad():
        got = []
        for part in use.split(size):
            w = x[part[:, None] + back].cuda()
            p = torch.stack([net(w).view(-1, 3, 3).softmax(-1)[:, 1] for net in nets]).mean(0)
            got.append((p[:, 0] - p[:, 2]).cpu())
    out[full] = torch.cat(got).numpy()
    return out


def average(v, segment):
    """Exponential average that starts again with every segment; NaN until one half-life of data is in it."""
    a, out = 0.5 ** (1 / HALF), np.full(len(v), np.nan)
    for s in np.unique(segment):
        i = np.flatnonzero(segment == s)
        known = np.isfinite(v[i])
        total, weight = (lfilter([1 - a], [1, -a], u) for u in (np.where(known, v[i], 0), known.astype(float)))
        out[i] = np.where(weight > 0.499, total / np.maximum(weight, 1e-9), np.nan)
    return out


def correlation(signal, move, day):
    """Rank correlation with its 95% interval."""
    ok = np.isfinite(signal) & np.isfinite(move)
    s, m = (rankdata(v[ok]) - (ok.sum() + 1) / 2 for v in (signal, move))
    sums = np.stack([np.bincount(day[ok], w) for w in (s * m, s * s, m * m)], 1)
    draws = np.random.default_rng(0).multinomial(len(sums), np.full(len(sums), 1 / len(sums)), 5000) @ sums
    of = lambda t: t[..., 0] / np.sqrt(t[..., 1] * t[..., 2])
    return [float(of(sums.sum(0))), *np.percentile(of(draws), [2.5, 97.5]).tolist()]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    nets, every, latest, smooth, moves, number = None, [], [], [], [[] for _ in SPANS], []
    for n, day in enumerate(DAYS):
        x, _, segment = load_days([day])
        path = OUT / f"{day}.npy"
        if not path.exists():
            nets = nets or [net.cuda() for net in Models().nets]
            np.save(path, leans(x, segment, nets))
        lean, mid = np.load(path), (x[:, 0].astype(float) + x[:, 2]) / 2
        row = np.arange(0, len(x), 4)
        keep = slice(None, None, EVERY)
        every.append(lean)
        latest.append(lean[keep]), smooth.append(average(lean, segment[row])[keep]), number.append(np.full(len(row[keep]), n))
        for (a, b), out in zip(SPANS, moves):
            i = row[keep]
            end = np.minimum(i + 4 * b, len(x) - 1)
            m = mid[end] / mid[np.minimum(i + 4 * a, len(x) - 1)] - 1
            out.append(np.where((i + 4 * b < len(x)) & (segment[end] == segment[i]), m, np.nan))
    for gap in (1, 10, 60, 300):
        a, b = (np.concatenate([v[c] for v in every]) for c in (slice(None, -gap), slice(gap, None)))
        ok = np.isfinite(a) & np.isfinite(b)
        print(f"the lean and itself {gap} s later: {np.corrcoef(a[ok], b[ok])[0, 1]:.2f}")
    day = np.concatenate(number)
    result = {"spans": SPANS, "days": len(DAYS)}
    for name, signal in (("latest", latest), ("average", smooth)):
        result[name] = [correlation(np.concatenate(signal), np.concatenate(m), day) for m in moves]
        for (a, b), (r, low, high) in zip(SPANS, result[name]):
            print(f"{name:8} {a:3} to {b:3} s later: {r:+.4f} [{low:+.4f}, {high:+.4f}]")
    (OUT.parent / "longer.json").write_text(json.dumps(result, indent=1))
