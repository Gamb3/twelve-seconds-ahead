"""Run every training of a sweep config. Finished runs are skipped and interrupted ones resume, so just rerun it."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from queue import Queue

import yaml

ROOT = Path(__file__).resolve().parents[1]


def runs(sweep, models):
    keys = list(sweep["grid"])
    for values in product(*sweep["grid"].values()):
        for model in models:
            # a name under `arms` stands for a model with settings of its own; any other name is the model itself
            cfg = {**sweep["base"], **dict(zip(keys, values)), "model": model, **sweep.get("arms", {}).get(model, {})}
            yield "_".join([model, *(f"{k}{v}" for k, v in zip(keys, values))]), cfg


def launch(job):
    name, cfg, out, extra, slots = job
    if (out / "result.json").exists():
        return name, 0
    out.mkdir(parents=True, exist_ok=True)
    gpu = slots.get()
    env = os.environ | ({"CUDA_VISIBLE_DEVICES": gpu} if gpu else {})
    with open(out / "log.txt", "a") as log:
        code = subprocess.run([sys.executable, "-m", "lob.train", json.dumps(cfg), str(out), *extra],
                              stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env).returncode
    slots.put(gpu)
    print(("finished " if code == 0 else f"FAILED (exit {code}) ") + name, flush=True)
    return name, code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit", type=int, help="batches per epoch, for a smoke test; saved to a separate folder")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids; each takes a group's `workers` runs")
    parser.add_argument("--group", type=int, help="run only this group of the config")
    parser.add_argument("--workers", type=int, help="override the number of parallel runs per GPU")
    args = parser.parse_args()
    sweep = yaml.safe_load(args.config.read_text())
    if args.max_epochs:
        sweep["base"]["max_epochs"] = args.max_epochs
    root = ROOT / "results" / (sweep["name"] + ("_smoke" if args.limit else ""))
    extra = ["--limit", str(args.limit)] if args.limit else []
    failed = []
    for i, group in enumerate(sweep["groups"]):
        if args.group not in (None, i):
            continue
        slots = Queue()
        for gpu in args.gpus.split(",") * (args.workers or group["workers"]):
            slots.put(gpu)
        jobs = [(name, cfg, root / name, extra, slots) for name, cfg in runs(sweep, group["models"])]
        with ThreadPoolExecutor(slots.qsize()) as pool:
            failed += [name for name, code in pool.map(launch, jobs) if code]
    print(f"sweep complete, {len(failed)} failed: {failed}")
    sys.exit(bool(failed))
