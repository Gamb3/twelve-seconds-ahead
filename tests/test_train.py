import numpy as np
import pytest
import torch

import lob.train as T
from lob.data.windows import Windows

CFG = {"model": "slstm", "model_args": {"features": 4, "hidden": 4}, "k": 100, "seed": 0, "protocol": "paper", "labels": "released",
       "batch": 16, "lr": 0.01, "clip": 1.0, "max_epochs": 5, "patience": 10, "lr_patience": 1, "lr_factor": 0.5, "penalty": 1e-5}


@pytest.fixture(autouse=True)
def tiny_data(monkeypatch):
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(200, 4, generator=g), torch.randint(0, 3, (200,), generator=g)
    w = Windows(x, y, torch.arange(9, 200), np.arange(191) // 50, window=10)
    monkeypatch.setattr(T, "fi2010_windows", lambda *a: {"train": w, "val": w, "test": w})


def losses(result):
    return [(e["train_loss"], e["val_loss"], e["lr"]) for e in result["log"]]


@pytest.mark.parametrize("evals", [1, 3])  # with 3, the interruption falls in the middle of an epoch
def test_interrupted_run_resumes_exactly(tmp_path, monkeypatch, evals):
    cfg = {**CFG, "evals": evals}
    whole = T.train(cfg, tmp_path / "whole", "cpu")
    save, calls = T._save, []

    def interrupt(obj, path):
        save(obj, path)
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(T, "_save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        T.train(cfg, tmp_path / "cut", "cpu")
    monkeypatch.setattr(T, "_save", save)
    resumed = T.train(cfg, tmp_path / "cut", "cpu")
    assert losses(resumed) == losses(whole)
    a, b = (np.load(tmp_path / d / "predictions.npz")["test_prob"] for d in ("whole", "cut"))
    assert np.array_equal(a, b)


def test_early_stopping_and_best_weights(tmp_path):
    r = T.train({**CFG, "lr": 0.3, "max_epochs": 60, "patience": 3}, tmp_path / "run", "cpu")
    val = [e["val_loss"] for e in r["log"]]
    assert r["best_epoch"] == int(np.argmin(val)) + 1
    assert r["epochs"] == 60 or r["epochs"] == r["best_epoch"] + 3


def test_more_checks_per_epoch_do_not_change_the_training(tmp_path):
    cfg = {**CFG, "max_epochs": 2, "lr_patience": 100}
    once, often = (T.train({**cfg, "evals": n}, tmp_path / str(n), "cpu") for n in (1, 4))
    assert [e["epoch"] for e in often["log"]] == [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]
    assert [e["val_loss"] for e in often["log"][3::4]] == [e["val_loss"] for e in once["log"]]


@pytest.mark.parametrize("drop_last", [True, False])
def test_parts_add_up_to_one_pass(drop_last):
    w = Windows(torch.randn(200, 4), torch.zeros(200), torch.arange(9, 200), np.zeros(191), window=10)
    def ends(**k):
        return [x[:, -1] for x, _ in w.batches(16, True, torch.Generator().manual_seed(1), drop_last, **k)]
    whole, split = ends(), [b for p in range(4) for b in ends(part=p, parts=4)]
    assert len(whole) == len(split) == (11 if drop_last else 12)
    assert all(torch.equal(a, b) for a, b in zip(whole, split))
