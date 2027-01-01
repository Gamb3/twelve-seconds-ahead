"""Time training steps of each model on real FI-2010 windows and extrapolate to one epoch."""

import argparse
import time

import lob  # noqa: F401  (sets up the GPU compiler, must come before torch)
import torch

from lob.data.windows import fi2010_windows
from lob.models import build, compile_if_useful

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["mlp", "lstm", "lstm2", "slstm", "slstm2", "deeplob", "deeplob_paper"])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    w = fi2010_windows(100, "paper", device="cuda")
    for name in args.models:
        begin = time.perf_counter()
        model = build(name).cuda()
        compiled = not args.no_compile and compile_if_useful(model)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        batches = w["train"].batches(args.batch, shuffle=True, drop_last=True)
        for i, (x, y) in zip(range(args.steps + args.warmup), batches):
            if i == args.warmup:
                torch.cuda.synchronize()
                start = time.perf_counter()
                setup = start - begin
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - start) / args.steps
        print(f"{name:14} {ms:6.1f} ms/step  {ms * (len(w['train']) // args.batch) / 1e3:6.0f} s/epoch (training only), "
              f"warm-up {setup:.0f} s{', compiled' if compiled else ''}", flush=True)
