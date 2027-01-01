"""Baselines that every network has to beat."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOOKBACKS = (1, 2, 3, 5, 10, 20, 50)
THRESHOLDS = (1e-6, 1e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3)


def numpy_windows(w, size=8192):
    """Mid-price history and last snapshot of every sample."""
    mids, last = [], []
    for x, _ in w.batches(size):
        mids.append(((x[..., 0].double() + x[..., 2].double()) / 2).cpu().numpy())
        last.append(x[:, -1].cpu().numpy())
    return np.concatenate(mids), np.concatenate(last), w.y[w.ends].cpu().numpy()


def past_move(mid, h):
    """The dataset's own label formula applied to the past: mean of the last h mid-prices against the one before."""
    return mid[:, -h:].mean(1) / mid[:, -h - 1] - 1


def to_class(move, threshold):
    return np.where(move > threshold, 0, np.where(move < -threshold, 2, 1))


def fit_past_rule(mid, y, h):
    """Pick the threshold, and whether to follow or fade the move, on training data."""
    move = past_move(mid, h)
    options = [(s, t) for s in (1, -1) for t in THRESHOLDS]
    sign, threshold = max(options, key=lambda o: (to_class(o[0] * move, o[1]) == y).mean())
    return lambda m: to_class(sign * past_move(m, h), threshold)


def tabular(mid, last):
    """Past moves in basis points, spread and size imbalance: inputs for the logistic regression."""
    moves = [1e4 * past_move(mid, h) for h in LOOKBACKS] + [1e4 * (mid[:, -1] / mid[:, -1 - h] - 1) for h in LOOKBACKS]
    ask, bid = last[:, 1::4], last[:, 3::4]
    imbalance = (np.cumsum(bid, 1) - np.cumsum(ask, 1)) / (np.cumsum(bid, 1) + np.cumsum(ask, 1))
    spread = 1e4 * (last[:, 0] - last[:, 2]) / mid[:, -1]
    return np.clip(np.column_stack([*moves, spread, imbalance]), -100, 100)


def fit_logistic(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(x, y)
