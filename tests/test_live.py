import json

import numpy as np
import pytest
import torch

from lob.data import bybit as B
from lob.live.engine import GROUPS, KS, RUNS, LiveBook, Models, PaperTrades, Session, activity, fan

pytest.importorskip("orjson")


def random_messages(n=3000, seed=0):
    """A wandering book with pauses, missing updates and new snapshots."""
    rng = np.random.default_rng(seed)
    ts, u, out, mid = 1_000_000, 10, [], 500_000
    for i in range(n):
        ts += int(rng.choice([20, 100, 101, 300, 2500], p=[0.2, 0.5, 0.25, 0.045, 0.005]))
        u += 1 if rng.random() > 0.003 else 2
        mid += int(rng.integers(-1, 2))
        full = i == 0 or rng.random() < 0.004
        level = lambda p: [f"{p * 0.1:.1f}", str(round(float(rng.random()), 3) if full or rng.random() > 0.15 else 0)]
        b = [level(mid - j) for j in (range(1, 15) if full else rng.choice(14, 4, False) + 1)] + ([] if full else [[f"{(mid + j) * 0.1:.1f}", "0"] for j in range(4)])
        a = [level(mid + j) for j in (range(1, 15) if full else rng.choice(14, 4, False) + 1)] + ([] if full else [[f"{(mid - j) * 0.1:.1f}", "0"] for j in range(4)])
        out.append({"type": "snapshot" if full else "delta", "ts": ts, "data": {"b": b, "a": a, "u": u}})
    return out


@pytest.mark.parametrize("seed", range(4))
def test_live_book_equals_the_training_data_code(seed):
    messages = random_messages(seed=seed)
    want = B.rebuild([json.dumps(m).encode() for m in messages])
    book = LiveBook()
    rows = [r for m in messages for r in book.feed(m)]
    keep = want["ts"] < book.last_ts  # rebuild also writes the row of the final moment, which live is still open
    assert len(rows) > 500 and [r[0] for r in rows] == want["ts"][keep].tolist()
    np.testing.assert_array_equal(np.stack([r[1] for r in rows]), want["x"][keep])
    live, batch = np.array([r[2] for r in rows]), want["segment"][keep]
    assert (np.diff(live) == np.diff(batch)).all() and len(set(live)) > 5


def test_score_uses_the_training_label():
    rng = np.random.default_rng(0)
    n, mids = 700, 50_000 + 0.05 * np.cumsum(rng.integers(-6, 7, 700))
    segment, thresholds = (np.arange(n) >= 400).astype(int), [3e-5, 8e-5, 1e-4]
    s, guesses = Session(thresholds), []
    for t in range(n):
        s.add(250 * t, np.array([mids[t], 1, mids[t], 1], np.float64), segment[t])
        p = rng.dirichlet(np.ones(3), len(KS))
        s.predict(p), guesses.append(p.argmax(1))
    for i, k in enumerate(KS):
        y = B.classes(B.moves(mids, segment, k), thresholds[i])
        g, ok = np.array(guesses)[:, i], y >= 0
        sided = ok & (g != 1)
        assert s.score[i] == {"n": ok.sum(), "right": (g == y)[ok].sum(), "sided": sided.sum(),
                              "sided_right": (g == y)[sided].sum(), "sided_flat": (y[sided] == 1).sum()}


def test_window_needs_100_rows_without_a_gap():
    s = Session([0, 0, 0])
    for t in range(150):
        s.add(t, np.ones(40), int(t >= 30))
        assert (s.window() is not None) == (t >= 129)
    assert s.unbroken() == 100


def test_fan_is_the_weighted_mix_of_past_moves():
    atoms = [np.linspace(1, 3, 200), np.linspace(-1, 1, 200), np.linspace(-3, -1, 200)]
    np.testing.assert_allclose(fan([0, 1, 0], atoms), np.arange(-0.8, 0.81, 0.2), atol=0.02)
    np.testing.assert_allclose(fan([1 / 3] * 3, atoms), np.arange(-2.4, 2.41, 0.6), atol=0.03)
    assert (fan([0.6, 0.3, 0.1], atoms) > fan([0.1, 0.3, 0.6], atoms)).all()


@pytest.mark.skipif(not list(RUNS.glob("slstm_flow_seed*/best.pt")), reason="Phase 5 models not on this machine")
def test_what_is_shown_is_what_the_models_compute():
    rng = np.random.default_rng(0)
    mid = 50_000 + 0.1 * np.cumsum(rng.integers(-2, 3, 100))
    x = np.zeros((100, 40), np.float32)
    for lv in range(10):
        x[:, 4 * lv], x[:, 4 * lv + 2] = mid + 0.1 * (lv + 1), mid - 0.1 * lv
        x[:, 4 * lv + 1], x[:, 4 * lv + 3] = rng.random(100) + 0.1, rng.random(100) + 0.1
    m = Models()
    prob, lean, memory, share = m.read(x)
    with torch.no_grad():
        logits = torch.stack([net(torch.from_numpy(x)[None])[0].view(3, 3) for net in m.nets])
    np.testing.assert_allclose(prob, logits.softmax(-1).mean(0), atol=1e-5)
    np.testing.assert_allclose(lean[:, -1].mean(0), prob[:, 0] - prob[:, 2], atol=1e-5)
    bias = m.nets[0].model.fc.bias.view(3, 3)
    np.testing.assert_allclose(share.sum(0) + (bias[:, 0] - bias[:, 2]).numpy(), logits[0, :, 0] - logits[0, :, 2], atol=1e-4)
    assert memory.shape == (64, 100) and set(m.push(x, 1)) == set(GROUPS)
    assert sorted(c for cols in GROUPS.values() for c in cols) == list(range(60))  # everything except the spread


def test_activity_by_hand():
    mid = 100 + np.random.default_rng(0).random(130)
    got = activity(mid)
    assert len(got) == 31
    for i in (0, 30):
        w = mid[i : i + 100]
        assert got[i] == pytest.approx(np.mean([1e4 * abs(w[j] / w[j - 4] - 1) for j in range(4, 100)]))


def test_paper_trades_by_a_plain_loop(tmp_path):
    rng, n = np.random.default_rng(1), 4000
    bid = 50_000 + 0.1 * np.cumsum(rng.integers(-3, 4, n))
    ask, segment = bid + 0.1 * rng.integers(1, 4, n), (np.arange(n) >= 2100).astype(int)
    prob = rng.dirichlet(np.ones(3) * 2, n)
    p = PaperTrades(tmp_path / "t.jsonl", gap=0.6, hold=50)
    for t in range(n):
        p.on_row(250 * t, np.array([ask[t], 1, bid[t], 1]), segment[t])
        p.on_prediction(prob[t])
    lean = prob[:, 0] - prob[:, 2]
    want, t = [], 0
    while t + 51 < 2100:  # up to the gap: a signal at t opens at t + 1 and closes 50 rows later, one trade at a time
        if abs(lean[t]) < 0.6:
            t += 1
            continue
        a, b = t + 1, t + 51
        want.append((250 * a, 1e4 * (bid[b] / ask[a] - 1) if lean[t] > 0 else -1e4 * (ask[b] / bid[a] - 1)))
        t = b
    assert len(want) > 20 and [x["ts"] for x in p.closed][: len(want)] == [w[0] for w in want]
    np.testing.assert_allclose([x["bp"] for x in p.closed][: len(want)], [w[1] for w in want])
    assert all(t["end"] - t["ts"] == 12_500 and abs(t["lean"]) >= 0.6 and t["side"] == np.sign(t["lean"]) for t in p.closed)
    assert all((t["ts"] < 250 * 2100) == (t["end"] < 250 * 2100) for t in p.closed)  # none spans the gap
    again = PaperTrades(tmp_path / "t.jsonl", gap=0.6, hold=50)  # the history survives a restart
    assert again.closed == p.closed and again.view()["n"] == len(p.closed)
