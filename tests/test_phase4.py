import numpy as np
import pytest
import torch

import lob.train as T
from lob.data.fi2010 import DEFAULT_DIR
from lob.data.windows import Windows, fi2010_windows
from lob.models import MODELS, build, compile_if_useful
from lob.models.inputs import TRANSFORMS, mid, mid_relative, order_flow

ARMS = [("slstm", "mid"), ("slstm", "window"), ("slstm", "scaled"), ("slstm", "bin"), ("slstm", "mid+flow"),
        ("binctabl", "raw"), ("deeplob_norm", "mid"), ("hybrid", "mid"), ("hybrid", "mid+flow"), ("hybrid", "raw")]


def book(n=8, t=100, seed=0):
    """Random but valid books: ordered prices on a 0.0001 grid, positive sizes."""
    g = torch.Generator().manual_seed(seed)
    centre = 0.26 + 1e-4 * torch.randint(-1, 2, (n, t), generator=g).cumsum(1)
    steps = 1e-4 * torch.arange(1, 11)
    size = 0.001 + 0.01 * torch.rand(n, t, 20, generator=g)
    ask, bid = centre[..., None] + steps, centre[..., None] - steps
    return torch.stack([ask, size[..., :10], bid, size[..., 10:]], -1).flatten(-2)


def test_binctabl_has_the_published_size():
    assert sum(p.numel() for p in build("binctabl").parameters()) == 11_446


def test_binctabl_sees_only_the_last_ten_rows():
    model, x = build("binctabl").eval(), book()
    y = x.clone()
    y[:, :90] = book(seed=1)[:, :90]
    assert torch.equal(model(x), model(y))


@pytest.mark.parametrize("name,inputs", ARMS)
def test_arm_overfits_one_batch(name, inputs):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model, x, y = build(name, inputs=inputs), book(16), torch.randint(0, 3, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        if loss < 0.2:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss < 0.3
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("kind", ["mid", "scaled"])
def test_price_level_does_not_matter_but_moves_do(kind):
    x = book()
    y = x.clone()
    y[..., 0::2] *= 1.5
    f = TRANSFORMS[kind]
    torch.testing.assert_close(f(x), f(y), atol=5e-3, rtol=1e-3)
    assert not torch.allclose(f(x)[:, 0], f(x)[:, -1], atol=0.1)


def test_mid_relative_by_hand():
    x = torch.ones(1, 2, 40, dtype=torch.float64)
    x[0, 0, 0], x[0, 0, 2] = 99.0, 97.0  # mid 98
    x[0, 1, 0], x[0, 1, 2] = 101.0, 99.0  # mid 100, the reference
    y = mid_relative(x)
    torch.testing.assert_close(y[0, :, 0], torch.tensor([-100.0, 100.0], dtype=torch.float64))
    torch.testing.assert_close(y[0, :, 2], torch.tensor([-300.0, -100.0], dtype=torch.float64))
    torch.testing.assert_close(mid(y)[0], torch.tensor([-200.0, 0.0], dtype=torch.float64))
    assert (y[..., 1::2] == 0).all()  # log of size 1


def test_order_flow_by_hand():
    x = torch.ones(1, 5, 40, dtype=torch.float64)
    x[..., 0::4], x[..., 2::4] = 101.0, 99.0
    # best ask: size 1, 3 (two added), price falls with size 2 (all new), price rises to size 4 (old size 2 gone), same
    x[0, :, 0] = torch.tensor([101, 101, 100, 101, 101.0])
    x[0, :, 1] = torch.tensor([1, 3, 2, 4, 4.0])
    # best bid: price rises with size 5 at row 2, falls back at row 3
    x[0, :, 2] = torch.tensor([99, 99, 99.5, 99, 99.0])
    x[0, :, 3] = torch.tensor([1, 1, 5, 2, 1.0])
    f = order_flow(x)
    assert f.shape == (1, 5, 21)
    ask = torch.asinh(torch.tensor([0, 2, 2, -2, 0.0], dtype=torch.float64) / 2.8)
    bid = torch.asinh(torch.tensor([0, 0, 5, -5, -1.0], dtype=torch.float64) / 2.0)
    torch.testing.assert_close(f[0, :, 0], ask)
    torch.testing.assert_close(f[0, :, 1], bid)
    assert (f[0, :, 2:20] == 0).all()
    torch.testing.assert_close(f[0, 0, 20], torch.tensor(200.0, dtype=torch.float64))


@pytest.mark.skipif(not (torch.version.cuda and torch.cuda.is_available()), reason="needs an NVIDIA GPU")
def test_compiled_hybrid_matches_uncompiled():
    torch.manual_seed(0)
    model, x, y = build("hybrid", inputs="mid+flow").cuda().double(), book(64).cuda().double(), torch.randint(0, 3, (64,)).cuda()
    results = []
    for _ in range(2):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        results.append((loss.detach(), torch.autograd.grad(loss, list(model.parameters()))))
        assert compile_if_useful(model)
    torch.testing.assert_close(results[1], results[0])


CFG = {"model": "lstm", "model_args": {"hidden": 8}, "k": 10, "seed": 0, "protocol": "clean", "labels": "future", "batch": 32,
       "lr": 0.003, "clip": 1.0, "max_epochs": 3, "patience": 3, "lr_patience": 2, "lr_factor": 0.5, "penalty": 0.0}


def fake_data(columns=None):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 40, generator=g)
    y = torch.randint(0, 3, (400,) if columns is None else (400, columns), generator=g)
    ends = torch.arange(99, 400)
    w = Windows(x, y, ends, np.arange(301) // 60)
    return {"train": w, "val": w, "test": w}


def test_test_set_stays_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "fi2010_windows", lambda *a: fake_data() | {"test": None})
    r = T.train({**CFG, "test": False}, tmp_path / "a", "cpu")
    assert "test" not in r and "val" in r
    assert not [k for k in np.load(tmp_path / "a" / "predictions.npz") if k.startswith("test")]


def test_several_horizons(tmp_path, monkeypatch):
    data = fake_data(3)
    data["train"].y[350:, 2] = -1
    monkeypatch.setattr(T, "fi2010_windows", lambda *a: data)
    r = T.train({**CFG, "k": [10, 50, 100], "model_args": {"hidden": 8, "classes": 9}, "test": False}, tmp_path / "a", "cpu")
    p = np.load(tmp_path / "a" / "predictions.npz")
    assert p["val_prob"].shape == (301, 3, 3) and set(r["val"]) == {"10", "50", "100"}
    logits, y = T.predict(T.build("lstm", hidden=8, classes=9), data["val"])
    by_hand = [torch.nn.functional.cross_entropy(logits[y[:, i] >= 0][:, 3 * i : 3 * i + 3], y[:, i][y[:, i] >= 0], reduction="sum") for i in range(3)]
    torch.testing.assert_close(T.loss_of(logits, y), sum(by_hand) / (y >= 0).sum())


@pytest.mark.skipif(not (DEFAULT_DIR / "raw").exists(), reason="FI-2010 not downloaded")
def test_horizon_columns_equal_single_horizons():
    many = fi2010_windows([10, 50, 100], "clean", "future")
    for i, k in enumerate((10, 50, 100)):
        one = fi2010_windows(k, "clean", "future")
        for part in ("train", "val"):
            y = many[part].y[many[part].ends][:, i]
            assert torch.equal(many[part].ends[y >= 0], one[part].ends)
            assert torch.equal(y[y >= 0], one[part].y[one[part].ends])


@pytest.mark.parametrize("name", MODELS)
def test_every_model_accepts_several_horizons(name):
    assert build(name, classes=15)(book(2)).shape == (2, 15)


def test_tick_inputs_do_not_reveal_the_price_level():
    """The same book in ticks at two price levels: `ticks` sees no difference, `mid` does."""
    def at(price):
        offsets = torch.arange(10, dtype=torch.double) * 0.01
        x = torch.ones(1, 100, 40, dtype=torch.double)
        x[..., 0::4], x[..., 2::4] = price + 0.01 + offsets, price - offsets
        return x

    low, high = at(60.0), at(100.0)
    model = build("mlp", inputs="ticks0.01+flow")
    seen = []
    model.model.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    model.double()
    model(low), model(high)
    torch.testing.assert_close(seen[0], seen[1], atol=1e-6, rtol=0)
    assert seen[0].shape == (1, 100, 61) and (mid_relative(low) - mid_relative(high)).abs().max() > 1
    torch.testing.assert_close(seen[0][0, 0, [0, 2, 4, 60]], torch.tensor([0.5, -0.5, 1.5, 1.0], dtype=torch.double), atol=1e-6, rtol=0)
    moved = high.clone()
    moved[:, :50, 0::2] += 0.1  # the earlier rows were 0.1 higher: a move of about 10 bp, still seen in bp
    model(moved)
    assert abs((seen[2] - seen[1])[0, 0, 0].item() - 1e4 * 0.1 / 100.005) < 1e-6
