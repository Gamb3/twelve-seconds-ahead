"""Phase 4, TEST set: tables and differences fixed before scoring. Reads results/final_test_phase4.
python scripts/evaluate/phase4.py   (from the project root, on a machine with the Python environment)"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from lob.data.windows import fi2010_windows
from lob.metrics import confusion, scores
from lob.models.baselines import fit_past_rule, numpy_windows

K, SEEDS, DRAWS = (10, 50, 100), (0, 1, 2), 2000
FUTURE = [
    "phase4a/slstm_raw",
    "phase4a/slstm_mid",
    "phase4b/slstm_flow",
    "phase4a/binctabl",
    "phase4a/deeplob",
    "phase4b/deeplob_mid",
    "phase4b/hybrid_flow",
    "phase4c/slstm_multi",
    "phase4d/mlpgate_flow",
]
RELEASED = ["phase4r/slstm_flow", "phase4r/binctabl", "phase4r/deeplob"]
BEST, B = "phase4b/slstm_flow", "phase4a/binctabl"
PAIRS = {
    "future": [
        (BEST, "phase4a/slstm_raw"),
        ("avg " + BEST, "avg " + B),
        (BEST, B),
        ("avg " + BEST, "past rule"),
        ("avg " + BEST, BEST),
        ("phase4a/slstm_mid", "phase4a/slstm_raw"),
        (BEST, "phase4a/slstm_mid"),
        ("phase4b/hybrid_flow", BEST),
        ("phase4c/slstm_multi", BEST),
        (BEST, "phase4d/mlpgate_flow"),
        ("phase4b/deeplob_mid", "phase4a/deeplob"),
        (BEST, "phase4a/deeplob"),
    ],
    "released": [
        ("avg phase4r/slstm_flow", "avg phase4r/binctabl"),
        ("phase4r/slstm_flow", "phase4r/binctabl"),
        ("avg phase4r/slstm_flow", "past rule"),
    ],
}


def load(arm, k, s):
    d, a = "results/final_test_phase4", arm.replace("/", "__")
    try:
        f = np.load(f"{d}/{a}_k{k}_seed{s}.npz")
        return f["test_prob"], f["test_y"], f["test_segment"]
    except FileNotFoundError:
        f = np.load(f"{d}/{a}_seed{s}.npz")
        i = (10, 20, 30, 50, 100).index(k)
        m = f["test_y"][:, i] >= 0
        return f["test_prob"][m, i], f["test_y"][m, i], f["test_segment"][m]


def job(a):
    labels, k = a
    out = {}  # name -> (seeds, days, 3, 3) confusions, (seeds, days) loss sums, surest-direction accuracy
    w = fi2010_windows(k, "clean", labels)
    mid, _, y = numpy_windows(w["train"])
    rule = fit_past_rule(mid, y, k // 10)
    m, _, yt = numpy_windows(w["test"])
    seg = w["test"].segment
    days = np.unique(seg)
    p = rule(m)
    per_day = lambda c: np.stack([confusion(yt[seg == d], c[seg == d]) for d in days])
    out["past rule"] = per_day(p)[None], None, np.nan
    for arm in FUTURE if labels == "future" else RELEASED:
        r = [load(arm, k, s) for s in SEEDS]
        for x in r:
            assert (x[1] == yt).all() and (x[2] == seg).all()
        for name, ps in ((arm, [x[0] for x in r]), ("avg " + arm, [np.mean([x[0] for x in r], 0)])):
            sure = []
            for q in ps:
                e = q[:, 0] - q[:, 2]
                o = np.argsort(-abs(e), kind="stable")[: len(yt) // 10]
                mo = yt[o] != 1
                sure.append(100 * (np.where(e > 0, 0, 2)[o] == yt[o])[mo].mean())
            nll = [-np.log(np.clip(q[np.arange(len(yt)), yt], 1e-9, 1)) for q in ps]
            out[name] = (
                np.stack([per_day(q.argmax(1)) for q in ps]),
                np.array([[l[seg == d].sum() for d in days] for l in nll]),
                np.mean(sure),
            )
    return labels, k, out


def value(o, metric, days):
    cm = o[0][:, days].sum(1)
    if metric == "loss":
        return np.nan if o[1] is None else (o[1][:, days].sum(1) / cm.sum((1, 2))).mean()
    return 100 * np.mean([scores(c)[metric] for c in cm])


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        R = {(l, k): o for l, k, o in pool.map(job, product(("future", "released"), K))}
    for labels in ("future", "released"):
        O = {k: R[labels, k] for k in K}
        n = O[10]["past rule"][0].shape[1]
        whole = np.arange(n)
        print(
            f"\nTEST, {labels} labels, {n} stock-days. Per horizon {K}, then mean. 'sure': surest 10% of direction calls, % right when the price moved"
        )
        for a in O[10]:
            f, c, l = ([value(O[k][a], m, whole) for k in K] for m in ("f1", "mcc", "loss"))
            print(
                f"{a:26} F1 {' '.join(f'{x:.1f}' for x in f)}  {np.mean(f):.1f} | MCC {' '.join(f'{x:.1f}' for x in c)}  {np.mean(c):.1f} | loss {' '.join(f'{x:.4f}' for x in l)}  {np.mean(l):.4f} | sure {' '.join(f'{O[k][a][2]:.0f}' for k in K)}"
            )
        draws = np.random.default_rng(0).integers(n, size=(DRAWS, n))
        print("Differences, 95% interval over stock-days:")
        for a, b in PAIRS[labels]:
            line = f"{a} - {b}:"
            for m in ("f1", "mcc", "loss"):
                if m == "loss" and "past rule" in (a, b):
                    continue
                per = [value(O[k][a], m, whole) - value(O[k][b], m, whole) for k in K]
                d = [np.mean([value(O[k][a], m, x) - value(O[k][b], m, x) for k in K]) for x in draws]
                u = ".4f" if m == "loss" else ".1f"
                line += f"  {m} {np.mean(per):+{u}} [{np.percentile(d, 2.5):+{u}}, {np.percentile(d, 97.5):+{u}}] ({' '.join(f'{x:+{u}}' for x in per)})"
            print(line)
