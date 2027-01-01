"""Simple baselines on Bybit: majority, past-only rule, logistic regression. python scripts/evaluate/phase5_baselines.py val|test
Writes results/phase5_baselines_<part>.npz with class predictions (and logistic probabilities) per horizon."""

import sys
import lob, numpy as np
from concurrent.futures import ProcessPoolExecutor
from lob.data.bybit import bybit_windows
from lob.metrics import confusion, scores
from lob.models.baselines import fit_logistic, fit_past_rule, numpy_windows, tabular

KS = (10, 50, 100)
part = sys.argv[1]


def job(i):
    k = KS[i]
    w, _ = bybit_windows(list(KS), ("train", part))
    tr = w["train"]
    tr.ends = tr.ends[::3]  # 400k samples are plenty for these models
    mid, last, y = numpy_windows(tr)
    y = y[:, i]
    ok = y >= 0
    mid, last, y = mid[ok], last[ok], y[ok]
    m, l, yt = numpy_windows(w[part])
    yt = yt[:, i]
    rule = fit_past_rule(mid, y, min(k, 99))
    lr = fit_logistic(tabular(mid, last), y)
    return k, yt, rule(m), lr.predict_proba(tabular(m, l)).astype(np.float32), np.full(len(yt), np.bincount(y).argmax())


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(3) as p:
        for k, y, r, pl, maj in p.map(job, range(3)):
            ok = y >= 0
            nll = -np.log(pl[ok][np.arange(ok.sum()), y[ok]]).mean()
            for n, q in (("majority", maj), ("past rule", r), ("logistic", pl.argmax(1))):
                s = scores(confusion(y[ok], q[ok]))
                print(
                    part,
                    f"k={k:<3} {n:9} acc {100 * s['acc']:.1f} F1 {100 * s['f1']:.1f} MCC {100 * s['mcc']:.1f}"
                    + (f" loss {nll:.4f}" if n == "logistic" else ""),
                )
            out |= {f"y_{k}": y, f"rule_{k}": r, f"logistic_{k}": pl}
    np.savez_compressed(f"results/phase5_baselines_{part}.npz", **out)
