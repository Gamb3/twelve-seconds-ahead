"""Train one model and save everything needed to rebuild tables: config, versions, losses, weights, predictions."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import lob  # noqa: F401  (sets up the GPU compiler, must come before torch)
import numpy as np
import torch
from torch.nn import functional as F

from lob.data.fi2010 import ROOT
from lob.data.bybit import MARKETS, bybit_windows
from lob.data.trades import DIR as TRADES
from lob.data.windows import fi2010_windows
from lob.metrics import bootstrap, confusion, scores, selective
from lob.models import build, compile_if_useful


def get_windows(cfg, device, parts=("train", "val", "test")):
    """The data a run config asks for. cfg["dataset"] is "fi2010" (default) or "bybit"."""
    if cfg.get("dataset", "fi2010") == "bybit":
        return bybit_windows(cfg["k"], parts, device, skip=cfg.get("skip_days", ()), symbol=cfg.get("symbol", "BTCUSDT"),
                             every=cfg.get("every", 1), trades=TRADES if cfg.get("trades") else None,
                             stride={**MARKETS[cfg.get("symbol", "BTCUSDT")].stride, **cfg.get("stride", {})})[0]
    return fi2010_windows(cfg["k"], cfg["protocol"], cfg["labels"], device)


@torch.no_grad()
def predict(model, windows, size=1024):
    model.eval()
    logits, ys = zip(*((model(x), y) for x, y in windows.batches(size)))
    return torch.cat(logits), torch.cat(ys)


def loss_of(logits, y):
    """Cross-entropy. With several horizons, y is (batch, horizons), -1 where unlabelled, and logits (batch, 3 * horizons)."""
    if y.dim() == 1:
        return F.cross_entropy(logits, y)
    return F.cross_entropy(logits.view(len(y), y.shape[1], 3).transpose(1, 2), y, ignore_index=-1)


def _save(obj, path):
    """Write then rename, so an interrupted run never leaves half a file."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def evaluate(logits, y, segment, k):
    """Scores (per horizon if k is a list) and the arrays to store: prob, y and segment of every sample."""
    y = y.cpu().numpy()
    prob = logits.view(*y.shape, 3).softmax(-1).cpu().numpy()
    out = {"prob": prob.astype(np.float32), "y": y.astype(np.int8), "segment": segment}
    if y.ndim == 1:
        return _scores(y, prob, segment), out
    keep = [y[:, i] >= 0 for i in range(len(k))]
    return {str(h): _scores(y[m, i], prob[m, i], segment[m]) for i, (h, m) in enumerate(zip(k, keep))}, out


def _scores(y, prob, segment):
    r = scores(confusion(y, prob.argmax(1)))
    r["f1_interval"] = bootstrap(y, prob.argmax(1), segment)
    for t in (0.6, 0.9):
        r[f"selective_{t}"], r[f"coverage_{t}"] = selective(y, prob, t)
    return r


def git_commit():
    if "LOB_COMMIT" in os.environ:  # set on machines that hold a copy of the code without its git history
        return os.environ["LOB_COMMIT"]
    out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or None


def train(cfg, out, device="cuda", limit=None):
    """Run or resume one training. `limit` caps batches per validation check, for smoke tests only.

    cfg["evals"] is the number of validation checks per epoch (default 1). `patience` and `lr_patience` count checks;
    `max_epochs` and the epochs reported in the log and result are passes over the training data.
    cfg["test"] = False leaves the test set untouched; scripts/final_test.py scores it once, at the end of a phase.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    evals = cfg.get("evals", 1)
    epochs = lambda checks: checks if evals == 1 else checks / evals
    result_path, ckpt_path = out / "result.json", out / "last.pt"
    if result_path.exists():
        return json.loads(result_path.read_text())
    torch.manual_seed(cfg["seed"])
    data = get_windows(cfg, device, ("train", "val", "test") if cfg.get("test", True) else ("train", "val"))
    model = build(cfg["model"], **cfg.get("model_args", {})).to(device)
    compiled = device != "cpu" and compile_if_useful(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    shuffle = torch.Generator().manual_seed(cfg["seed"])
    state = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "last_cut": 0, "log": [], "best": None}
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        shuffle.set_state(ckpt["shuffle"].cpu())
        state = ckpt["state"]

    while state["epoch"] < cfg["max_epochs"] * evals:  # state counts checks
        if state["epoch"] - state["best_epoch"] >= cfg["patience"]:
            break
        start, total, steps = time.perf_counter(), torch.zeros((), device=device), 0
        model.train()
        part, epoch_order = state["epoch"] % evals, shuffle.get_state()
        for x, y in data["train"].batches(cfg["batch"], shuffle=True, generator=shuffle, drop_last=True, part=part, parts=evals):
            opt.zero_grad()
            loss = loss_of(model(x), y)
            total += loss.detach()
            if cfg["penalty"] and hasattr(model, "penalty"):
                loss = loss + cfg["penalty"] * model.penalty()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            steps += 1
            if limit and steps >= limit:
                break
        if part < evals - 1:
            shuffle.set_state(epoch_order)  # the next check continues the same pass, also after an interruption
        logits, y = predict(model, data["val"])
        val_loss = loss_of(logits, y).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"validation loss is {val_loss} at epoch {epochs(state['epoch'] + 1)}")
        state["epoch"] += 1
        if val_loss < state["best_loss"]:
            state.update(best_loss=val_loss, best_epoch=state["epoch"],
                         best={k: v.detach().clone() for k, v in model.state_dict().items()})
        elif state["epoch"] - max(state["best_epoch"], state["last_cut"]) >= cfg["lr_patience"]:
            state["last_cut"] = state["epoch"]
            for group in opt.param_groups:
                group["lr"] *= cfg["lr_factor"]
        state["log"].append({"epoch": epochs(state["epoch"]), "train_loss": total.item() / steps, "val_loss": val_loss,
                             "lr": opt.param_groups[0]["lr"], "seconds": time.perf_counter() - start})
        print(f"{out.name} epoch {epochs(state['epoch'])}: train {total.item() / steps:.4f} val {val_loss:.4f} "
              f"best {epochs(state['best_epoch'])} ({state['log'][-1]['seconds']:.0f}s)", flush=True)
        _save({"model": model.state_dict(), "opt": opt.state_dict(), "shuffle": shuffle.get_state(), "state": state}, ckpt_path)

    model.load_state_dict(state["best"])
    result = {"config": cfg, "commit": git_commit(), "torch": torch.__version__, "limit": limit,
              "device": torch.cuda.get_device_name() if device != "cpu" else "cpu", "compiled": compiled,
              "params": sum(p.numel() for p in model.parameters()),
              "epochs": epochs(state["epoch"]), "best_epoch": epochs(state["best_epoch"]), "log": state["log"]}
    arrays = {}
    for part in ("val", "test") if cfg.get("test", True) else ("val",):
        logits, y = predict(model, data[part])
        result[part], more = evaluate(logits, y, data[part].segment, cfg["k"])
        arrays |= {f"{part}_{name}": a for name, a in more.items()}
    np.savez_compressed(out / "predictions.npz", **arrays)
    _save(state["best"], out / "best.pt")
    result_path.write_text(json.dumps(result, indent=1))
    ckpt_path.unlink()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="JSON config of one run")
    parser.add_argument("out")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    r = train(json.loads(args.config), args.out, args.device, args.limit)
    print(f"done {args.out}: best epoch {r['best_epoch']}, val loss {min(e['val_loss'] for e in r['log']):.4f}", flush=True)
