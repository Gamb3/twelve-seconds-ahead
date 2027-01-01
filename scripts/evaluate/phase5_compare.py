"""Phase 5 comparisons, fixed on 1 January 2027 at 10:50 Italian time, before any test prediction was made.

python scripts/evaluate/phase5_compare.py val|test     (from the project root, with the Python environment)
Networks are averages of their seeds' probabilities unless marked "single". The intervals resample hours, which ignores
dependence between hours and between seeds, so they are somewhat too narrow.
Questions, in order: (1) hybrid_flow - slstm_flow: does the hybrid's lead on FI-2010's test set hold on new data?
(2) slstm_flow - binctabl and - binctabl_flow, (3) hybrid_flow - deeplob_flow: does the spectral cell add anything?
(4) every network against the logistic regression and the past-only rule.
"""

import json, sys
from pathlib import Path
import numpy as np
from lob.metrics import confusion, scores

KS = (10, 50, 100)
ARMS = ["slstm_flow", "hybrid_flow", "deeplob_mid", "deeplob_flow", "binctabl", "binctabl_flow"]
R = Path("results")
PAIRS = [
    ("hybrid_flow", "slstm_flow"),
    ("slstm_flow", "binctabl"),
    ("slstm_flow", "binctabl_flow"),
    ("hybrid_flow", "deeplob_flow"),
    ("deeplob_flow", "deeplob_mid"),
    ("binctabl_flow", "binctabl"),
    ("slstm_flow", "logistic"),
    ("hybrid_flow", "logistic"),
    ("slstm_flow", "past rule"),
    ("hybrid_flow", "past rule"),
]


def runs(arm, part):
    out = []
    for d in sorted((R / "phase5").glob(f"{arm}_seed*")):
        if not (d / "result.json").exists():
            continue
        f = np.load(d / "predictions.npz" if part == "val" else R / "final_test_phase5" / f"phase5__{d.name}.npz")
        out.append((f[f"{part}_prob"], f[f"{part}_y"], f[f"{part}_segment"]))
    return out


def main(part):
    b = np.load(R / f"phase5_baselines_{part}.npz")
    P = {}
    single = {}
    y = seg = None
    for a in ARMS:
        r = runs(a, part)
        if not r:
            print("no finished runs:", a)
            continue
        y, seg = r[0][1], r[0][2]
        assert all((q[1] == y).all() for q in r)
        P[a] = np.mean([q[0] for q in r], 0)
        single[a] = [q[0] for q in r]
    for i, k in enumerate(KS):
        assert (b[f"y_{k}"] == y[:, i]).all()
    P["logistic"] = np.stack([b[f"logistic_{k}"] for k in KS], 1)
    hard = {"past rule": np.stack([b[f"rule_{k}"] for k in KS], 1)}
    hard |= {a: p.argmax(-1) for a, p in P.items()}
    hours = np.unique(seg, return_inverse=True)[1]
    H = hours.max() + 1
    cm = {a: np.zeros((3, H, 3, 3)) for a in hard}
    ll = {a: np.zeros((3, H)) for a in P}
    n = np.zeros((3, H))
    for i in range(3):
        ok = y[:, i] >= 0
        n[i] = np.bincount(hours[ok], minlength=H)
        for a, c in hard.items():
            np.add.at(cm[a][i], (hours[ok], y[ok, i], c[ok, i]), 1)
        for a, p in P.items():
            ll[a][i] = np.bincount(hours[ok], -np.log(np.clip(p[ok, i][np.arange(ok.sum()), y[ok, i]], 1e-9, 1)), H)
    draws = np.random.default_rng(0).integers(H, size=(1000, H))
    W = np.stack([np.bincount(d, minlength=H) for d in draws]).astype(float)

    def stat(a, w):
        c = np.einsum("bh,ihxy->bixy", w, cm[a])
        s = [[scores(q) for q in z] for z in c]
        o = {m: np.array([[100 * q[m] for q in z] for z in s]) for m in ("f1", "mcc")}
        if a in ll:
            o["loss"] = (w @ ll[a].T) / (w @ n.T)
        return o

    one = np.ones((1, H))
    S = {a: stat(a, one) for a in hard}
    B = {a: stat(a, W) for a in hard}
    print(f"{part.upper()}: {H} hours, {len(y)} samples. Horizons 2.5 / 12.5 / 25 s, then mean")
    for a in hard:
        print(
            f"{a:14}"
            + (f" ({len(single[a])} seeds)" if a in single else "          ")
            + "".join(
                f" | {m} {' '.join(f'{v:.4f}' if m == 'loss' else f'{v:.1f}' for v in S[a][m][0])}  {S[a][m].mean():.4f}"[
                    :60
                ]
                for m in S[a]
            )
        )
        if a in single:
            f = [
                np.mean([scores(confusion(y[y[:, i] >= 0, i], q[y[:, i] >= 0, i].argmax(1)))["f1"] for i in range(3)])
                * 100
                for q in single[a]
            ]
            print(f"{'':14}   single seeds, mean F1: {' '.join(f'{v:.1f}' for v in f)}")
    for a, c in PAIRS:
        if a not in S or c not in S:
            continue
        t = ""
        for m in ("loss", "f1", "mcc"):
            if m in S[a] and m in S[c]:
                d = (B[a][m] - B[c][m]).mean(1)
                u = ".4f" if m == "loss" else ".1f"
                t += f"  {m} {(S[a][m] - S[c][m]).mean():+{u}} [{np.percentile(d, 2.5):+{u}}, {np.percentile(d, 97.5):+{u}}]"
        print(f"{a} - {c}:{t}")
    return P, y, seg


if __name__ == "__main__":
    main(sys.argv[1])
