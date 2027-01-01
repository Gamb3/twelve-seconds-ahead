"""Crash check, validation days only: DeepLOB (mid inputs) trained on all 14 days, without 3-5 December, without three ordinary days."""

import sys
import json, lob, numpy as np
from pathlib import Path
from lob.metrics import confusion, scores

KS = (10, 50, 100)
R = Path("results")
A = {"all 14 days": "phase5/deeplob_mid", "no crash days": "phase5b/no_crash", "no 3 calm days": "phase5b/no_calm"}
P = {}
y = seg = None
for n, a in A.items():
    d = [np.load(f / "predictions.npz") for f in sorted(R.glob(a + "_seed*"))]
    assert len(d) == 5
    if y is None:
        y, seg = d[0]["val_y"], d[0]["val_segment"]
    assert all((q["val_y"] == y).all() for q in d)
    P[n] = [q["val_prob"] for q in d]
h = np.unique(seg, return_inverse=True)[1]
H = h.max() + 1
W = np.stack([np.bincount(d, minlength=H) for d in np.random.default_rng(0).integers(H, size=(1000, H))]).astype(float)
one = np.ones((1, H))


def stat(p, w):
    o = np.zeros((len(w), 3))
    for i in range(3):
        ok = y[:, i] >= 0
        c = np.zeros((H, 3, 3))
        np.add.at(c, (h[ok], y[ok, i], p[ok, i].argmax(1)), 1)
        l = np.bincount(h[ok], -np.log(np.clip(p[ok, i][np.arange(ok.sum()), y[ok, i]], 1e-9, 1)), H)
        s = [scores(q) for q in np.einsum("bh,hxy->bxy", w, c)]
        o += (
            np.c_[
                (w @ l) / (w @ np.bincount(h[ok], minlength=H)), [100 * q["f1"] for q in s], [100 * q["mcc"] for q in s]
            ]
            / 3
        )
    return o


M = {n: np.mean(p, 0) for n, p in P.items()}
B = {n: stat(p, W) for n, p in M.items()}
for n in A:
    print(
        f"{n:15} averaged: loss %.4f F1 %.1f MCC %.1f" % tuple(stat(M[n], one)[0]),
        "| single runs, MCC:",
        " ".join("%.1f" % stat(p, one)[0, 2] for p in P[n]),
        "loss:",
        " ".join("%.4f" % stat(p, one)[0, 0] for p in P[n]),
    )
for a, c in (("no crash days", "all 14 days"), ("no 3 calm days", "all 14 days"), ("no crash days", "no 3 calm days")):
    d = stat(M[a], one)[0] - stat(M[c], one)[0]
    q = np.percentile(B[a] - B[c], [2.5, 97.5], 0)
    print(
        f"{a} - {c}: "
        + "  ".join(f"{m} {d[i]:+.4f} [{q[0, i]:+.4f}, {q[1, i]:+.4f}]" for i, m in enumerate(("loss", "F1", "MCC")))
    )
