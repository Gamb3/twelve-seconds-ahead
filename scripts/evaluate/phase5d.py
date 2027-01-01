"""Phase 5d: more days and executed trades on Bitcoin. Written on 1 January 2027 before any of its models was trained.
python scripts/evaluate/phase5d.py trees val|test    gradient boosting on hand-made features (the pilot's), 60 days, every 4 s
python scripts/evaluate/phase5d.py val|test          comparison
Questions: (1) trades60 - book60, (2) trades60 - trades14, (3) does averaging the log-probabilities of trades60 and the trees
with equal weights beat trades60? Networks are averages of their seeds. Intervals resample hours."""

import sys
import lob, numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from lob.data import trades as T
from lob.data.bybit import MARKETS, bybit_windows, classes, half_ticks, load_days, moves
from lob.metrics import confusion, scores

KS = (10, 50, 100)
R = Path("results")
M = MARKETS["BTC60"]
L = (1, 2, 4, 10, 20, 50, 100)
ARMS = ("trades60", "book60", "trades14")
PAIRS = (("trades60", "book60"), ("trades60", "trades14"), ("trades60 + trees", "trades60"), ("trees", "trades60"))


def roll(v, n):
    c = np.r_[0, np.cumsum(v)]
    o = np.zeros(len(v))
    o[n:] = c[n + 1 :] - c[1:-n]
    o[:n] = c[1 : n + 1]
    return o


def lag(v, n):
    return np.r_[np.full(n, v[0]), v[:-n]] if n else v


def feats(day, thr, rows=None):
    """Features of chosen rows of one day. Everything looks back only. `rows` None: every 16th row, with its labels."""
    x, ts, seg = load_days([day], M.dir)
    mid = (x[:, 0].astype(float) + x[:, 2]) / 2
    t = T.trade_rows(day, ts, mid).astype(float)
    bs, as_ = x[:, 3::4].astype(float), x[:, 1::4].astype(float)
    A = (
        [1e4 * np.log(mid / lag(mid, n)) for n in L]
        + [(bs[:, :j].sum(1) - as_[:, :j].sum(1)) / (bs[:, :j].sum(1) + as_[:, :j].sum(1)) for j in (1, 3, 5, 10)]
        + [1e4 * (x[:, 0] - x[:, 2]) / mid, np.log(bs[:, 0]), np.log(as_[:, 0])]
    )
    pb, pa = x[:, 2], x[:, 0]
    lb, la = lag(pb, 1), lag(pa, 1)
    q, p = bs[:, 0], as_[:, 0]
    ofi = q * (pb >= lb) - lag(q, 1) * (pb <= lb) - p * (pa <= la) + lag(p, 1) * (pa >= la)
    A += [np.arcsinh(roll(ofi, n)) for n in L] + [
        roll(np.abs(1e4 * np.log(mid / lag(mid, 1))), n) for n in (20, 100, 400)
    ]
    for b, s in ((t[:, 0], t[:, 1]), (t[:, 3], t[:, 4])):
        A += (
            [np.arcsinh(roll(b - s, n)) for n in L]
            + [np.log1p(roll(b + s, n)) for n in (4, 20, 100)]
            + [roll(b - s, n) / (roll(b + s, n) + 1e-3) for n in (4, 20, 100)]
        )
    r = 1e4 * np.log(t[:, 5] / mid)
    A += (
        [1e4 * np.log(t[:, 2] / mid)]
        + [1e4 * np.log(t[:, 5] / lag(t[:, 5], n)) for n in L]
        + [r - roll(r, 1200) / np.minimum(np.arange(len(r)) + 1, 1200)]
    )
    X = np.stack(A, 1).astype("f4")
    if rows is not None:
        return X[rows]
    h = half_ticks(x, M.tick)
    y = np.stack([classes(moves(h, seg, k), c) for k, c in zip(KS, thr)], 1)
    i = np.arange(400, len(X), 16)
    return X[i], y[i]


def trees(part):
    from sklearn.ensemble import HistGradientBoostingClassifier as H

    w, thr = bybit_windows(list(KS), (part,), symbol="BTC60")
    ends = w[part].ends.numpy()
    with ProcessPoolExecutor(6) as p:
        F = list(p.map(partial(feats, thr=thr), M.split["train"]))
    X = np.concatenate([f[0] for f in F])
    Y = np.concatenate([f[1] for f in F])
    n = np.r_[0, np.cumsum([len(load_days([d], M.dir)[1]) for d in M.split[part]])]
    V = np.concatenate([feats(d, thr, ends[(ends >= a) & (ends < b)] - a) for d, a, b in zip(M.split[part], n, n[1:])])
    out = []
    for i in range(3):
        ok = Y[:, i] >= 0
        out.append(
            H(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=800,
                l2_regularization=10,
                early_stopping=False,
                random_state=0,
            )
            .fit(X[ok], Y[ok, i])
            .predict_proba(V)
        )
    np.savez_compressed(R / f"phase5d_trees_{part}.npz", prob=np.stack(out, 1).astype("f4"))
    print("trees done", part, len(X))


def load(part):
    P = {}
    y = seg = None
    for a in ARMS:
        d = [
            np.load(f / "predictions.npz" if part == "val" else R / "final_test_phase5d" / f"phase5d__{f.name}.npz")
            for f in sorted((R / "phase5d").glob(a + "_seed*"))
            if (f / "result.json").exists()
        ]
        if not d:
            print("no finished runs:", a)
            continue
        if y is None:
            y, seg = d[0][f"{part}_y"], d[0][f"{part}_segment"]
        assert all((q[f"{part}_y"] == y).all() for q in d)
        P[a] = [q[f"{part}_prob"] for q in d]
    S = P
    P = {a: np.mean(p, 0) for a, p in S.items()}
    f = R / f"phase5d_trees_{part}.npz"
    if f.exists():
        P["trees"] = np.load(f)["prob"]
        l = np.log(np.clip(P["trees"], 1e-6, 1)) + np.log(np.clip(P["trades60"], 1e-6, 1))
        e = np.exp(l / 2)
        P["trades60 + trees"] = e / e.sum(-1, keepdims=True)
    return S, P, y, seg


def main(part):
    S, P, y, seg = load(part)
    h = np.unique(seg, return_inverse=True)[1]
    H = h.max() + 1
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(d, minlength=H) for d in rng.integers(H, size=(1000, H))]).astype(float)
    one = np.ones((1, H))

    def stat(p, w):
        o = np.zeros((3, len(w), 2))
        for i in range(3):
            ok = y[:, i] >= 0
            c = np.zeros((H, 3, 3))
            np.add.at(c, (h[ok], y[ok, i], p[ok, i].argmax(1)), 1)
            l = np.bincount(h[ok], -np.log(np.clip(p[ok, i][np.arange(ok.sum()), y[ok, i]], 1e-9, 1)), H)
            o[i] = np.c_[
                (w @ l) / (w @ np.bincount(h[ok], minlength=H)),
                [100 * scores(q)["mcc"] for q in np.einsum("bh,hxy->bxy", w, c)],
            ]
        return o

    A = {a: stat(p, one)[:, 0] for a, p in P.items()}
    B = {a: stat(p, W) for a, p in P.items()}
    print(f"{part.upper()}: {H} hours, {len(y)} samples; 2.5 / 12.5 / 25 s")
    for a in P:
        print(
            f"{a:17} loss "
            + " ".join(f"{v:.4f}" for v in A[a][:, 0])
            + f" mean {A[a][:, 0].mean():.4f} | MCC "
            + " ".join(f"{v:.1f}" for v in A[a][:, 1])
            + f" mean {A[a][:, 1].mean():.1f}"
            + (
                f" | single runs, mean MCC " + " ".join(f"{stat(p, one)[:, 0, 1].mean():.1f}" for p in S[a])
                if a in S
                else ""
            )
        )
    for a, c in PAIRS:
        if a in P and c in P:
            d = B[a] - B[c]
            q = lambda v, f: f"{v[0]:{f}} [{np.percentile(v[1], 2.5):{f}}, {np.percentile(v[1], 97.5):{f}}]"
            print(
                f"{a} - {c}: loss "
                + q(((A[a] - A[c])[:, 0].mean(), d[:, :, 0].mean(0)), "+.4f")
                + " MCC "
                + q(((A[a] - A[c])[:, 1].mean(), d[:, :, 1].mean(0)), "+.2f")
                + " | MCC per horizon "
                + " ".join(q(((A[a] - A[c])[i, 1], d[i, :, 1]), "+.1f") for i in range(3))
            )


if __name__ == "__main__":
    trees(sys.argv[2]) if sys.argv[1] == "trees" else main(sys.argv[1])
