"""Train / validation / test windows, served from arrays that live on the training device."""

from dataclasses import dataclass

import numpy as np
import torch

from .fi2010 import DEFAULT_DIR, HORIZONS, future_labels, load

WINDOW = 100


@dataclass
class Windows:
    """Samples are (x[end - window + 1 : end + 1], y[end]) for each end in `ends`; nothing is copied up front."""

    x: torch.Tensor
    y: torch.Tensor
    ends: torch.Tensor
    segment: np.ndarray  # stock-day of each sample, for the bootstrap
    window: int = WINDOW
    deliver: str | None = None  # device to send batches to, if the arrays live elsewhere
    every: int = 1  # rows between two consecutive rows of a window

    def __len__(self):
        return len(self.ends)

    def batches(self, size, shuffle=False, generator=None, drop_last=False, part=0, parts=1):
        """Yield (x, y) batches of one pass, or of one of `parts` equal slices of that pass."""
        order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        ends = self.ends[order.to(self.ends.device)]
        offsets = torch.arange(1 - self.window, 1, device=ends.device) * self.every
        count = len(ends) // size if drop_last else -(-len(ends) // size)
        for i in range(count * part // parts, count * (part + 1) // parts):
            e = ends[i * size : (i + 1) * size]
            x, y = self.x[e[:, None] + offsets], self.y[e]
            yield (x, y) if self.deliver is None else (x.to(self.deliver), y.to(self.deliver))


def window_ends(segment, usable, window=WINDOW):
    """Rows that can end a window: usable, with the whole window inside one segment."""
    ends = np.arange(window - 1, len(segment))
    ends = ends[segment[ends] == segment[ends - window + 1]]
    return ends[usable[ends]]


def _concat(books):
    x = np.concatenate([b.x for b in books])
    segment, stock, offset = [], [], 0
    for b in books:
        segment.append(b.segment + offset)
        stock.append(b.stock)
        offset += b.segment[-1] + 1
    return x, np.concatenate(segment), np.concatenate(stock)


def fi2010_windows(k, protocol="clean", labels="released", device="cpu", data_dir=DEFAULT_DIR):
    """Return {"train", "val", "test"} Windows.

    protocol="paper": the split of the published code. Validation is the last 20% of the file, which is only the
        fifth stock, and windows may cross stocks and days. Only for comparing with published numbers.
    protocol="clean": validation is the last training day of every stock; windows stay inside one stock-day.
    k may be a list of horizons: y then has one column per horizon, with -1 where that horizon has no label.
    labels="released": the dataset's labels. labels="future": see fi2010.future_labels.
    """
    train_book = load("train", data_dir)
    test_books = [load(n, data_dir) for n in ("test7", "test8", "test9")]

    def label(book):
        if isinstance(k, (list, tuple)):
            return np.stack([one_label(book, h) for h in k], axis=1)
        return one_label(book, k)

    def one_label(book, h):
        return book.y[:, HORIZONS.index(h)] if labels == "released" else future_labels(book, h)

    def make(x, y, group, usable, segment):
        ends = window_ends(group, usable & (y >= 0).reshape(len(y), -1).any(1))
        return Windows(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
                       torch.from_numpy(ends).to(device), segment[ends])

    if labels not in ("released", "future"):
        raise ValueError(labels)
    y = label(train_book)
    x_test, seg_test, _ = _concat(test_books)
    y_test = np.concatenate([label(b) for b in test_books])
    n, seg = len(y), train_book.segment
    everything = np.ones(n, bool)
    if protocol == "paper":
        part = (np.arange(n) >= int(n * 0.8)).astype(int)
        is_val, group, group_test = part == 1, part, np.zeros(len(y_test), int)
    elif protocol == "clean":
        last_day = [seg[train_book.stock == s].max() for s in np.unique(train_book.stock)]
        is_val, group, group_test = np.isin(seg, last_day), seg, seg_test
    else:
        raise ValueError(protocol)
    return {
        "train": make(train_book.x, y, group, everything & ~is_val, seg),
        "val": make(train_book.x, y, group, is_val, seg),
        "test": make(x_test, y_test, group_test, np.ones(len(y_test), bool), seg_test),
    }
