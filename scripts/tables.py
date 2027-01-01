"""Summarise a sweep as mean and spread over seeds, next to published numbers where they exist."""

import argparse
import json
import sys
from collections import defaultdict

import numpy as np

from lob.data.fi2010 import ROOT

# Selective accuracy (%) at confidence 0.6 and 0.9 for k = 10, 50, 100: arXiv:2612.01811, Table I.
PUBLISHED = {
    "mlp": {0.6: (75.32, 52.64, 55.22), 0.9: (79.28, 58.71, 61.00)},
    "lstm": {0.6: (85.33, 78.83, 72.58), 0.9: (93.67, 90.21, 85.93)},
    "lstm2": {0.6: (86.19, 81.83, 76.90), 0.9: (94.23, 92.60, 89.28)},
    "slstm": {0.6: (86.55, 82.36, 78.55), 0.9: (95.18, 93.42, 91.71)},
    "slstm2": {0.6: (87.69, 83.62, 81.38), 0.9: (95.09, 94.05, 92.74)},
    "deeplob": {0.6: (87.40, 85.06, 84.68), 0.9: (94.91, 94.34, 94.29)},
}


def cell(values):
    v = 100 * np.asarray(values, dtype=float)
    return f"{v.mean():5.1f} ±{v.std(ddof=1):4.1f}" if len(v) > 1 else f"{v[0]:5.1f}      "


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted((ROOT / "results" / args.sweep).glob("*/result.json")):
        r = json.loads(path.read_text())
        groups[r["config"]["k"], r["config"]["model"], r["config"]["lr"]].append(r)
    print("Test set, mean ± standard deviation over seeds, in %. 'cov' is the share of samples answered.")
    published = args.sweep == "phase2"  # the only sweep on the published labels and split
    for (k, model, lr), rs in sorted(groups.items(), key=lambda g: (g[0][0], list(PUBLISHED).index(g[0][1]) if g[0][1] in PUBLISHED else 99)):
        get = lambda key: [r["test"][key] for r in rs]
        line = f"k={k:<3} {model:13} lr={lr:<6} n={len(rs)} acc {cell(get('acc'))}  F1 {cell(get('f1'))} "
        for t in (0.6, 0.9):
            line += f" | >{t}: {cell(get(f'selective_{t}'))} cov {100 * np.mean(get(f'coverage_{t}')):3.0f}"
            if published and model in PUBLISHED and k in (10, 50, 100):
                line += f" (paper {PUBLISHED[model][t][(10, 50, 100).index(k)]:.1f})"
        print(line + f" | best epoch {np.mean([r['best_epoch'] for r in rs]):.1f} of {np.mean([r['epochs'] for r in rs]):.1f}")
