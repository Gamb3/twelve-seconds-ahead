import numpy as np
import pytest
import torch

from lob.data import bybit as B
from lob.data import trades as T
from lob.models import build
from lob.models.inputs import trades
from test_bybit import fake_days

MS = lambda day: int(np.datetime64(day, "ms").astype(np.int64))


def test_bins_by_hand():
    b = T.to_bins(np.array([0, 1, 250, 250.5, 499, 750]), [10, 11, 12, 13, 14, 15.0], [1, 2, 3, 4, 5, 6.0],
                  np.array([True, False, True, True, False, True]), bins=5)
    np.testing.assert_array_equal(b[:, 0], [1, 3, 4, 6, 0])  # a trade exactly at a row's time belongs to that row
    np.testing.assert_array_equal(b[:, 1], [0, 2, 5, 0, 0])
    np.testing.assert_array_equal(b[:, 2], [10, 12, 14, 15, np.nan])


def test_rows_know_nothing_later_and_binance_comes_late(tmp_path):
    day, rng = "2026-12-01", np.random.default_rng(0)
    ms = np.sort(rng.uniform(5000, 60_000, 400))
    price, size, buy = 100 + rng.random(400), rng.random(400), rng.random(400) > 0.5

    def rows(seen_bybit, seen_binance, ts):
        np.savez(tmp_path / f"{day}.npz", bybit=T.to_bins(ms[seen_bybit], price[seen_bybit], size[seen_bybit], buy[seen_bybit]),
                 binance=T.to_bins(ms[seen_binance], price[seen_binance], size[seen_binance], buy[seen_binance]))
        return T.trade_rows(day, ts, np.full(len(ts), 99.0), tmp_path)

    everything, grid = np.ones(400, bool), np.arange(1000, 70_000, 250)
    full = rows(everything, everything, MS(day) + grid)
    assert full.shape == (len(grid), 6) and (full[grid < 5000][:, [2, 5]] == 99).all()  # no trade yet: our own mid-price
    for t in (12_000, 30_250, 59_750):  # deleting all trades after t (Binance: t - 250 ms) must not change the row of t
        part = rows(ms <= t, ms <= t - 250, MS(day) + grid)
        np.testing.assert_array_equal(part[grid <= t], full[grid <= t])
    t = 30_250
    inside = (ms > t - 250) & (ms <= t)
    assert full[grid == t][0, 0] == pytest.approx(size[inside & buy].sum(), rel=1e-6)
    late = (ms > t - 500) & (ms <= t - 250)
    assert full[grid == t][0, 4] == pytest.approx(size[late & ~buy].sum(), rel=1e-6)


def test_windows_with_trades_keep_book_and_labels(tmp_path, monkeypatch):
    split = fake_days(tmp_path) | {"train": ["a", "b"], "val": ["c"]}
    monkeypatch.setattr(B, "trade_rows", lambda day, ts, mid, folder: np.full((len(ts), 6), ord(day), np.float32))
    args = dict(data_dir=tmp_path, split=split)
    for skip in ((), ["a"]):
        plain, t0 = B.bybit_windows([10], skip=skip, **args)
        more, t1 = B.bybit_windows([10], skip=skip, trades="x", **args)
        assert t0 == t1
        for p in ("train", "val"):
            assert more[p].x.shape[1] == 46 and torch.equal(more[p].x[:, :40], plain[p].x)
            assert torch.equal(more[p].y, plain[p].y) and torch.equal(more[p].ends, plain[p].ends)
    assert set(more["train"].x[:, 40].tolist()) == {ord("b")}


def test_trade_features_by_hand():
    x = torch.ones(1, 100, 46, dtype=torch.double)
    x[..., 0::4][..., :10], x[..., 2:40:4] = 101.0, 99.0  # mid-price 100
    x[..., 40:46] = torch.tensor([0.3, 0.0, 100.01, 2.0, 0.5, 100.0], dtype=torch.double)
    x[0, :50, 45] = 100.1  # Binance was 10 bp higher in the first half
    f = trades(x)[0]
    np.testing.assert_allclose(f[0, :4], np.log1p([3, 0, 20, 5]))
    np.testing.assert_allclose(f[:, 4], 1.0, atol=1e-9)
    np.testing.assert_allclose(f[[0, 99], 5], [10, 0], atol=1e-9)
    np.testing.assert_allclose(f[[0, 99], 6], [5, -5], atol=1e-9)
    net = build("slstm", inputs="mid+flow+trades", classes=9)
    assert net(x.float()).shape == (1, 9) and net.model.norm.bn.num_features == 68
