"""Classification metrics, selective accuracy and a bootstrap over stock-days."""

import numpy as np


def confusion(y, p, classes=3):
    return np.bincount(classes * np.asarray(y) + np.asarray(p), minlength=classes**2).reshape(classes, classes)


def scores(cm):
    """Accuracy, macro F1 and Matthews correlation from a confusion matrix (rows = truth)."""
    cm = np.asarray(cm, dtype=float)
    n, hit, true, pred = cm.sum(), np.trace(cm), cm.sum(1), cm.sum(0)
    f1 = np.divide(2 * np.diag(cm), true + pred, out=np.zeros(len(cm)), where=true + pred > 0)
    denom = np.sqrt((n**2 - (pred**2).sum()) * (n**2 - (true**2).sum()))
    mcc = (hit * n - (true * pred).sum()) / denom if denom > 0 else 0.0
    return {"acc": hit / n, "f1": f1.mean(), "mcc": mcc}


def selective(y, prob, threshold):
    """Accuracy on predictions more confident than `threshold`, and the share of samples they cover."""
    keep = prob.max(1) > threshold
    acc = float((prob.argmax(1) == y)[keep].mean()) if keep.any() else float("nan")
    return acc, float(keep.mean())


def accuracy_coverage(y, prob):
    """Accuracy when answering only the most confident samples, for every coverage. Its mean is one number."""
    order = np.argsort(-prob.max(1), kind="stable")
    correct = (prob.argmax(1) == y)[order]
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(correct) / n


def bootstrap(y, p, groups, metric="f1", n=2000, seed=0):
    """95% interval of a metric, resampling whole stock-days because samples inside a day are not independent."""
    cms = np.stack([confusion(y[groups == g], p[groups == g]) for g in np.unique(groups)])
    draws = np.random.default_rng(seed).integers(len(cms), size=(n, len(cms)))
    return tuple(np.percentile([scores(cms[d].sum(0))[metric] for d in draws], [2.5, 97.5]))
