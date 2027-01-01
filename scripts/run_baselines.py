"""Baselines on FI-2010 under the clean protocol, for released and future-only labels. Fit on train, scored on test."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from lob.data.fi2010 import HORIZONS, ROOT
from lob.data.windows import fi2010_windows
from lob.metrics import bootstrap, confusion, scores
from lob.models.baselines import fit_logistic, fit_past_rule, numpy_windows, tabular


def run(job):
    labels, k = job
    w = fi2010_windows(k, "clean", labels)
    (mid, last, y), (mid_t, last_t, y_t) = numpy_windows(w["train"]), numpy_windows(w["test"])
    majority = np.bincount(y).argmax()
    predictions = {
        "majority": np.full(len(y_t), majority),
        "past rule": fit_past_rule(mid, y, k // 10)(mid_t),
        "logistic": fit_logistic(tabular(mid, last), y).predict(tabular(mid_t, last_t)),
    }
    rows = []
    for name, p in predictions.items():
        lo, hi = bootstrap(y_t, p, w["test"].segment)
        rows.append({"labels": labels, "k": k, "model": name, **scores(confusion(y_t, p)), "f1_lo": lo, "f1_hi": hi})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rs in pool.map(run, product(("released", "future"), HORIZONS)) for r in rs]
    out = ROOT / "results" / "baselines.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['labels']:9} k={r['k']:<4} {r['model']:10} acc {100 * r['acc']:.1f}  F1 {100 * r['f1']:.1f} "
              f"[{100 * r['f1_lo']:.1f}, {100 * r['f1_hi']:.1f}]  MCC {r['mcc']:.3f}")
