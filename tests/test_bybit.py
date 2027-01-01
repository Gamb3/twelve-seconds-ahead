import json

import numpy as np
import pytest
import torch

from lob.data import bybit as B

pytest.importorskip("orjson")


def message(kind, ts, u, bids, asks):
    side = lambda s: [[f"{p:.2f}", str(q)] for p, q in s]
    return json.dumps({"type": kind, "ts": ts, "data": {"b": side(bids), "a": side(asks), "u": u}}).encode()


def test_rebuild_by_hand():
    lines = [
        message("snapshot", 1000, 7, [(99.9, 1), (99.8, 2), (99.7, 3)], [(100.0, 4), (100.1, 5), (100.2, 6)]),
        message("delta", 1100, 8, [(99.9, 1.5)], []),
        message("delta", 1250, 9, [(99.9, 0)], [(100.0, 9)]),  # best bid removed, stamped exactly on a grid time
        message("delta", 1600, 10, [(99.95 + 0.05, 8)], [(100.0, 0)]),  # the bid moves up to 100.0, the ask away
    ]
    r = B.rebuild(lines, levels=2)
    assert r["ts"].tolist() == [1000, 1250, 1500]
    np.testing.assert_allclose(r["x"], [
        [100.0, 4, 99.9, 1, 100.1, 5, 99.8, 2],
        [100.0, 9, 99.8, 2, 100.1, 5, 99.7, 3],
        [100.0, 9, 99.8, 2, 100.1, 5, 99.7, 3]], rtol=1e-6)
    assert r["segment"].tolist() == [0, 0, 0] and r["info"]["crossed"] == 0


def test_rebuild_breaks_at_missing_updates_and_gaps():
    book = [(99.9, 1), (99.8, 2)], [(100.0, 4), (100.1, 5)]
    lines = [message("snapshot", 1000, 1, *book), message("delta", 1200, 2, [], []),
             message("delta", 1400, 4, [], []),  # update 3 is missing: unusable until the next snapshot
             message("snapshot", 2000, 5, *book), message("delta", 2100, 6, [], []),
             message("delta", 9100, 7, [], []), message("delta", 9300, 8, [], [])]  # 7 s of silence
    r = B.rebuild(lines, levels=2)
    assert r["ts"].tolist() == [1000, 1250, 2000, 2250, 2500, 2750, 3000, 9250]
    s = r["segment"]
    assert len(set(s[:2])) == 1 and len(set(s[2:7])) == 1 and len({s[0], s[2], s[7]}) == 3
    assert r["info"]["missing_updates"] == 1 and r["info"]["stale_gaps"] == 1


def test_moves_by_hand():
    mid = np.array([100, 100, 102, 104, 106, 50, 50, 50.0])
    seg = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    m = B.moves(mid, seg, 3, smooth=2)
    np.testing.assert_allclose(m[:2], [103 / 100 - 1, 105 / 100 - 1])  # rows 2-3, then rows 3-4
    assert np.isnan(m[2:]).all()


def fake_days(tmp_path, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    for i, day in enumerate("abc"):
        mid = 60000 + 0.1 * np.cumsum(rng.integers(-2, 3, n))
        x = np.zeros((n, 40), np.float32)
        for lv in range(10):
            x[:, 4 * lv], x[:, 4 * lv + 2] = mid + 0.1 * (lv + 1), mid - 0.1 * lv
            x[:, 4 * lv + 1], x[:, 4 * lv + 3] = rng.random(n) + 0.1, rng.random(n) + 0.1
        np.savez(tmp_path / f"{day}.npz", x=x, ts=86_400_000 * i + 250 * np.arange(n), segment=np.arange(n) // 800)
    return {"train": ["a"], "val": ["b"], "test": ["c"]}


def test_windows_stay_in_segments_and_labels_use_only_the_future(tmp_path):
    split, stride = fake_days(tmp_path), {"train": 1, "val": 1, "test": 1}
    w, thresholds = B.bybit_windows([10, 50], ("train", "val"), data_dir=tmp_path, split=split, stride=stride)
    assert set(w) == {"train", "val"}
    ends = w["train"].ends.numpy()
    assert (ends // 800 == (ends - 99) // 800).all()
    share = np.bincount(w["train"].y[w["train"].ends][:, 1].clamp(min=0).numpy(), minlength=3) / len(ends)
    assert abs(share[1] - 1 / 3) < 0.05
    with np.load(tmp_path / "a.npz") as f:
        x, seg = f["x"].copy(), f["segment"]
    t, mid = 300, B.half_ticks(x)
    before = [B.moves(mid, seg, k)[t] for k in (10, 50)]
    changed = mid.copy()
    changed[:t] += 1000  # the past must not matter
    assert [B.moves(changed, seg, k)[t] for k in (10, 50)] == pytest.approx(before, abs=1e-12)
    changed = mid.copy()
    changed[t + 51 :] += 1000  # nor what comes after the horizon
    assert [B.moves(changed, seg, k)[t] for k in (10, 50)] == pytest.approx(before, abs=1e-12)


def test_split_is_by_date_without_overlap():
    days = [d for p in ("train", "val", "test") for d in B.SPLIT[p]]
    assert days == sorted(set(days)) and [len(B.SPLIT[p]) for p in ("train", "val", "test")] == [14, 3, 4]
    assert days[0] == "2026-11-30" and days[-1] == "2026-12-20"


def test_test_days_are_loaded_only_on_request(tmp_path):
    split = fake_days(tmp_path)
    (tmp_path / "c.npz").unlink()
    w, _ = B.bybit_windows([10], ("train", "val"), data_dir=tmp_path, split=split)
    assert "test" not in w and isinstance(w["val"].x, torch.Tensor)


def test_batches_are_the_rows_up_to_each_end(tmp_path):
    w = B.bybit_windows([10], ("train",), data_dir=tmp_path, split=fake_days(tmp_path))[0]["train"]
    x, y = next(w.batches(8))
    for i, e in enumerate(w.ends[:8].tolist()):
        assert torch.equal(x[i], w.x[e - 99 : e + 1]) and torch.equal(y[i], w.y[e])


def test_skipped_days_give_no_windows_but_keep_the_labels(tmp_path):
    split = fake_days(tmp_path) | {"train": ["a", "b"], "val": ["c"]}
    full, t_full = B.bybit_windows([10, 50], data_dir=tmp_path, split=split)
    part, t_part = B.bybit_windows([10, 50], data_dir=tmp_path, split=split, skip=["b"])
    assert t_part == t_full and torch.equal(part["val"].y, full["val"].y)
    n = len(part["train"].ends)
    assert set(part["train"].segment) <= set(range(24)) and 0 < n < len(full["train"].ends)
    assert torch.equal(part["train"].y[part["train"].ends], full["train"].y[full["train"].ends[:n]])


def test_sparse_windows_reach_further_back_and_stay_in_segments(tmp_path):
    split, stride = fake_days(tmp_path), {"train": 1, "val": 1, "test": 1}
    args = dict(data_dir=tmp_path, split=split, stride=stride)
    w = B.bybit_windows([10], ("train",), every=5, **args)[0]["train"]
    dense = B.bybit_windows([10], ("train",), **args)[0]["train"]
    ends = w.ends.numpy()
    assert ends.min() == 99 * 5 and (ends // 800 == (ends - 99 * 5) // 800).all()
    assert torch.equal(w.y, dense.y)  # the labels do not depend on the window
    x, _ = next(w.batches(4))
    assert torch.equal(x[2], w.x[torch.arange(ends[2] - 495, ends[2] + 1, 5)])


def test_markets_are_split_by_date():
    sol = B.MARKETS["SOLUSDT"]
    days = [d for p in ("train", "val", "test") for d in sol.split[p]]
    assert days == sorted(set(days)) and len(days) == 76 and (days[0], days[-1]) == ("2026-10-17", "2026-12-31")
    assert B.half_ticks(np.array([[60.66, 1, 60.65, 1]], np.float32), sol.tick).tolist() == [12131]
