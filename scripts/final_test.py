"""Score finished runs on the test set, once, at the end of a phase.

python scripts/final_test.py <name> <sweep/arm> [<sweep/arm> ...]
Loads the best weights of every run of each arm, predicts the test windows and writes
results/final_test_<name>/<sweep>__<run>.npz with test_prob, test_y and test_segment, as the runs do for validation.
Refuses to run twice under the same name, so that no choice can quietly be made on the test set.
"""

import argparse
import json
from datetime import datetime, timezone

import lob  # noqa: F401  (must come before torch)
import numpy as np
import torch

from lob.data.fi2010 import ROOT
from lob.models import build
from lob.train import evaluate, get_windows, predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    out = ROOT / "results" / f"final_test_{args.name}"
    out.mkdir(parents=True)  # fails if it exists
    runs = []
    for arm in args.arms:
        sweep, model = arm.split("/")
        found = [p.parent for p in sorted((ROOT / "results" / sweep).glob(f"{model}_*/result.json"))
                 if p.parent.name[len(model) + 1 :].startswith(("k", "seed"))]
        if not found:
            raise SystemExit(f"no finished runs for {arm}")
        runs += [(sweep, d) for d in found]
    (out / "used.json").write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "arms": args.arms}, indent=1))
    data = {}
    for sweep, d in runs:
        cfg = json.loads((d / "result.json").read_text())["config"]
        key = json.dumps([cfg.get(n) for n in ("dataset", "symbol", "every", "trades", "k", "protocol", "labels")])
        if key not in data:
            data[key] = get_windows(cfg, "cuda", ("val", "test"))
        model = build(cfg["model"], **cfg.get("model_args", {})).cuda()
        model.load_state_dict(torch.load(d / "best.pt", map_location="cuda", weights_only=True))
        # the stored validation predictions must come back, or the wrong weights or settings were loaded
        val = evaluate(*predict(model, data[key]["val"]), data[key]["val"].segment, cfg["k"])[1]["prob"]
        gap = np.abs(val - np.load(d / "predictions.npz")["val_prob"]).max()
        if gap > 1e-3:
            raise SystemExit(f"{d.name}: validation predictions differ by {gap}")
        _, arrays = evaluate(*predict(model, data[key]["test"]), data[key]["test"].segment, cfg["k"])
        np.savez_compressed(out / f"{sweep}__{d.name}.npz", **{f"test_{n}": a for n, a in arrays.items()})
    print(f"{len(runs)} runs scored on the test set into {out}")
