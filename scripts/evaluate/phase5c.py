"""Phase 5c (SOL, minutes ahead). Written on 1 January 2027 before any SOL model was trained; the input change below came after
one early validation check, and before any result on the test days. Inputs measure the book in ticks, not bp (see inputs.py).
python scripts/evaluate/phase5c.py base val|test     baselines (slow part, writes phase5c_base_<part>.npz)
python scripts/evaluate/phase5c.py val|test          comparison
Networks are averages of 5 seeds. Intervals resample blocks of 4 hours.
Questions: (1) is there any skill at 1, 5 and 15 minutes (MCC above 0 and above the logistic regression)? (2) do the longer
windows help (slstm_long - slstm, deeplob_long - deeplob)?"""

import sys
import lob, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from lob.data.bybit import MARKETS, bybit_windows, load_days
from lob.metrics import confusion, scores

KS = (25, 60, 300, 900)
NAMES = ("25 s", "1 min", "5 min", "15 min")
ARMS = ("slstm", "slstm_long", "deeplob", "deeplob_long", "deeplob_bp")
R = Path("results")
M = MARKETS["SOLUSDT"]


def windows(part):
    return bybit_windows(list(KS), ("train", part) if part != "train" else ("train",), symbol="SOLUSDT")[0]


def base(part):
    from lob.models.baselines import fit_logistic, fit_past_rule, numpy_windows, tabular

    w = windows(part)
    tr = w["train"]
    tr.ends = tr.ends[::4]
    mid, last, y = numpy_windows(tr)
    m, l, yt = numpy_windows(w[part])
    X, Xt = tabular(mid, last), tabular(m, l)
    X[:, 14] = np.rint((last[:, 0] - last[:, 2]) / M.tick)
    Xt[:, 14] = np.rint((l[:, 0] - l[:, 2]) / M.tick)  # spread in ticks
    out = {"ends": w[part].ends.numpy(), "y": yt}
    for i, k in enumerate(KS):
        ok = y[:, i] >= 0
        out[f"rule_{k}"] = fit_past_rule(mid[ok], y[ok, i], min(k, 99))(m)
        out[f"logistic_{k}"] = fit_logistic(X[ok], y[ok, i]).predict_proba(Xt).astype(np.float32)
    np.savez_compressed(R / f"phase5c_base_{part}.npz", **out)
    print("baselines done", part)


def load(part):
    """Every model's probabilities on the samples they all share (long windows start later in the day)."""
    b = np.load(R / f"phase5c_base_{part}.npz")
    P = {"logistic": (b["ends"], np.stack([b[f"logistic_{k}"] for k in KS], 1))}
    hard = (b["ends"], np.stack([b[f"rule_{k}"] for k in KS], 1))
    for a in ARMS:
        d = [
            np.load(f / "predictions.npz" if part == "val" else R / "final_test_phase5c" / f"phase5c__{f.name}.npz")
            for f in sorted((R / "phase5c").glob(a + "_seed*"))
            if (f / "result.json").exists()
        ]
        if not d:
            print("no finished runs:", a)
            continue
        ends = bybit_windows(list(KS), (part,), symbol="SOLUSDT", every=5 if a.endswith("long") else 1)[0][
            part
        ].ends.numpy()
        assert all(len(q[f"{part}_y"]) == len(ends) for q in d)
        P[a] = (ends, np.mean([q[f"{part}_prob"] for q in d], 0), [q[f"{part}_prob"] for q in d], d[0][f"{part}_y"])
    return b, P, hard


def mcc(y, c):
    return 100 * scores(confusion(y, c))["mcc"]


def f1(y, c):
    return 100 * scores(confusion(y, c))["f1"]


def main(part):
    b, P, hard = load(part)
    x, ts, seg = load_days(M.split[part], M.dir)
    ask, bid = x[:, 0].astype(float), x[:, 2].astype(float)
    block = ts // (4 * 3_600_000)
    rng = np.random.default_rng(0)
    mid = (ask + bid) / 2
    print(f"{part.upper()}: {len(M.split[part])} days, spread {np.median(1e4 * (ask - bid) / mid):.2f} bp median")
    for i, k in enumerate(KS):
        r = 1e4 * np.abs(mid[k:] / mid[:-k] - 1)[seg[k:] == seg[:-k]]
        print(
            f"  {NAMES[i]:6} absolute move: median {np.median(r):.1f} bp"
        )

    def cm(e, y, c, i):
        ok = y[:, i] >= 0
        u, h = np.unique(block[e[ok]], return_inverse=True)
        o = np.zeros((len(u), 3, 3))
        np.add.at(o, (h, y[ok, i], c[ok, i]), 1)
        return o

    def boot(o, f):
        return np.percentile(
            [100 * scores(o[rng.integers(len(o), size=len(o))].sum(0))[f] for _ in range(500)], [2.5, 97.5]
        )

    print("\nMCC [95%] and F1")
    rows = {"past rule": (hard[0], b["y"], hard[1])} | {
        a: (p[0], p[3] if len(p) > 3 else b["y"], p[1].argmax(-1)) for a, p in P.items()
    }
    for a, (e, y, c) in rows.items():
        t = f"{a:13}"
        for i in range(4):
            o = cm(e, y, c, i)
            q = boot(o, "mcc")
            s = scores(o.sum(0))
            t += f" | {NAMES[i]} {100 * s['mcc']:+.1f} [{q[0]:+.1f},{q[1]:+.1f}] F1 {100 * s['f1']:.1f}"
        print(t)
        if len(P.get(a, ())) > 3:
            print(
                "   single runs, MCC: "
                + " | ".join(
                    " ".join(f"{mcc(y[y[:, i] >= 0, i], p[y[:, i] >= 0, i].argmax(1)):.1f}" for p in P[a][2])
                    for i in range(4)
                )
            )
    print("\nright side when the price moved, % of cases (50 is guessing)")
    for a, p in P.items():
        y = p[3] if len(p) > 3 else b["y"]
        up = p[1][..., 0] > p[1][..., 2]
        print(f"{a:13}" + " | ".join(f"{NAMES[i]} {100 * (up[y[:, i] % 2 == 0, i] == (y[y[:, i] % 2 == 0, i] == 0)).mean():.1f}" for i in range(4)))
    print("\nlog loss minus that of always giving the training frequencies (1/3 each); negative is better")
    for a, p in P.items():
        y = p[3] if len(p) > 3 else b["y"]
        print(
            f"{a:13}",
            " ".join(
                f"{NAMES[i]} {-np.log(np.clip(p[1][y[:, i] >= 0, i][np.arange((y[:, i] >= 0).sum()), y[y[:, i] >= 0, i]], 1e-9, 1)).mean() - np.log(3):+.4f}"
                for i in range(4)
            ),
        )


if __name__ == "__main__":
    base(sys.argv[2]) if sys.argv[1] == "base" else main(sys.argv[1])
