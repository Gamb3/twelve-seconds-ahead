import numpy as np
import pytest
import torch

from lob.data.fi2010 import DEFAULT_DIR, Book, future_labels, load
from lob.data.windows import Windows, fi2010_windows, window_ends
from lob.metrics import accuracy_coverage, bootstrap, confusion, scores, selective

needs_data = pytest.mark.skipif(not (DEFAULT_DIR / "raw").exists(), reason="FI-2010 not downloaded")


@needs_data
def test_files_are_stock_by_stock_and_day_by_day():
    train = load("train")
    assert [len(np.unique(train.segment[train.stock == s])) for s in range(5)] == [7] * 5
    for name in ("test7", "test8", "test9"):
        book = load(name)
        assert book.stock.max() == 4 and book.segment.max() == 4


@needs_data
def test_clean_split_covers_all_stocks_and_never_crosses_days():
    book = load("train")
    w = fi2010_windows(100, "clean")
    for part in ("train", "val"):
        ends = w[part].ends.numpy()
        assert (book.segment[ends] == book.segment[ends - 99]).all()
        assert set(book.stock[ends]) == set(range(5))
    assert not set(w["train"].segment) & set(w["val"].segment)


@needs_data
def test_paper_split_validates_on_one_stock_and_has_published_sizes():
    w = fi2010_windows(100, "paper")
    assert (len(w["train"]), len(w["val"]), len(w["test"])) == (203_701, 50_851, 139_488)
    assert set(load("train").stock[w["val"].ends.numpy()]) == {4}


def test_windows_do_not_see_the_future():
    x, y = torch.randn(300, 4), torch.zeros(300, dtype=torch.long)
    before = next(Windows(x, y, torch.tensor([150]), np.zeros(1), 100).batches(1))[0].clone()
    x[151:] = 99.0
    after = next(Windows(x, y, torch.tensor([150]), np.zeros(1), 100).batches(1))[0]
    assert torch.equal(before, after) and torch.equal(after[0, -1], x[150]) and after.shape == (1, 100, 4)


def test_window_ends_respect_segments_and_usable_rows():
    segment = np.array([0] * 5 + [1] * 4)
    assert window_ends(segment, np.ones(9, bool), 3).tolist() == [2, 3, 4, 7, 8]
    assert window_ends(segment, np.arange(9) != 3, 3).tolist() == [2, 4, 7, 8]


def test_future_labels_shift_within_a_day():
    y = np.tile(np.arange(6)[:, None], (1, 5))
    book = Book(np.zeros((6, 40)), y, np.array([0, 0, 0, 1, 1, 1]), np.zeros(6))
    assert future_labels(book, 20).tolist() == [2, -1, -1, 5, -1, -1]


def test_metrics_on_hand_worked_example():
    y, p = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2])
    s = scores(confusion(y, p))
    assert s["acc"] == 0.75 and np.isclose(s["f1"], (2 / 3 + 2 / 3 + 1) / 3) and np.isclose(s["mcc"], 7 / 10)
    prob = np.array([[0.9, 0.1, 0], [0.4, 0.5, 0.1], [0.2, 0.7, 0.1], [0, 0.2, 0.8]])
    assert selective(y, prob, 0.6) == (1.0, 0.75)
    assert accuracy_coverage(y, prob)[1].tolist() == [1, 1, 1, 0.75]
    lo, hi = bootstrap(np.tile(y, 10), np.tile(p, 10), np.repeat(np.arange(10), 4))
    assert np.isclose(lo, s["f1"]) and np.isclose(hi, s["f1"])


@needs_data
@pytest.mark.parametrize("k", [10, 20, 30, 50, 100])
def test_future_labels_do_not_depend_on_past_moves(k):
    book = load("test7")
    mid, r = (book.x[:, 0].astype(float) + book.x[:, 2]) / 2, 12
    t = np.arange(r, len(mid) - r - 1)
    t = t[book.segment[t - r] == book.segment[t + r + 1]]
    moves = np.stack([(mid[t + o + 1] - mid[t + o]) / mid[t] for o in range(-r, r)], 1) * 1e4
    y = future_labels(book, k)[t]
    sign = (y == 0).astype(float) - (y == 2)
    weight = np.linalg.lstsq(np.c_[moves, np.ones(len(t))], sign, rcond=None)[0][:-1]
    assert np.abs(weight[:r]).max() < 0.1 * np.abs(weight).max()
