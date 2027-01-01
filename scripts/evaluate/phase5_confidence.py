"""How good are up/down calls at each confidence? sLSTM, average of 5 seeds, the four test days (description only, nothing is chosen)."""

import sys
import numpy as np
from lob.live.engine import *

P = np.mean(
    [
        np.load(f)["test_prob"]
        for f in sorted((ROOT / "results" / "final_test_phase5").glob("phase5__slstm_flow_seed*.npz"))
    ],
    0,
)
x, ts, s = load_days(SPLIT["test"])
mid = half_ticks(x)
W, thr = bybit_windows(list(KS), ("test",))
w = W["test"].ends.numpy()
hour = ts[w] // 3_600_000
rng = np.random.default_rng(0)
for i, k in enumerate(KS):
    m = 1e4 * moves(mid, s, k)[w]
    ok = ~np.isnan(m)
    y = classes(m / 1e4, thr[i])
    t = P[:, i].argmax(1)
    c = P[:, i].max(1)
    side = ok & (t != 1)
    d = np.where(t == 0, 1, -1)
    print(
        f'{k / 4} s: picks a side {100 * side.sum() / ok.sum():.0f}% of the time; highest confidence on a side {c[side].max():.2f}; "little change" calls above 60%: {100 * (ok & (t == 1) & (c > 0.6)).sum() / ok.sum():.1f}% of the time'
    )
    for a, b in (
        (0.33, 0.4),
        (0.4, 0.45),
        (0.45, 0.5),
        (0.5, 0.55),
        (0.55, 0.6),
        (0.6, 0.65),
        (0.65, 0.7),
        (0.7, 0.8),
        (0.8, 1),
    ):
        g = side & (c >= a) & (c < b)
        n = g.sum()
        if n < 50:
            print(f"   {a:.2f}-{b:.2f}: {n} samples")
            continue
        r = y[g] == t[g]
        u, h = np.unique(hour[g], return_inverse=True)
        q = rng.integers(len(u), size=(500, len(u)))
        z = np.percentile(np.bincount(h, r)[q].sum(1) / np.bincount(h)[q].sum(1), [2.5, 97.5])
        mv = (m * d)[g]
        print(
            f"   {a:.2f}-{b:.2f}: {100 * n / ok.sum():6.2f}% of time, {len(u)} hours | right {100 * r.mean():.0f}% [{100 * z[0]:.0f},{100 * z[1]:.0f}] | flat {100 * (y[g] == 1).mean():.0f}% | wrong way {100 * (y[g] == 2 - t[g]).mean():.0f}% | average gain {mv.mean():+.2f} bp, beyond 10 bp {100 * (mv > 10).mean():.1f}%"
        )
