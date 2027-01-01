"""Check that the GPU trains correctly: same data and weights on CPU and GPU must give the same losses."""

import copy
import time

import lob  # noqa: F401  (sets up the GPU compiler, must come before torch)
import torch
from torch import nn


class SmallLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 64, batch_first=True)
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        return self.fc(self.lstm(x)[0][:, -1])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, (1, 2), stride=(1, 2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, (4, 1)), nn.LeakyReLU(0.01), nn.BatchNorm2d(16),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))


def train(model, x, y, device, steps=30):
    model = copy.deepcopy(model).to(device)
    x, y = x.to(device), y.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, (time.perf_counter() - start) / steps


def main():
    print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible to PyTorch")
    print("device:", torch.cuda.get_device_name(0))
    torch.manual_seed(0)
    x = torch.randn(64, 100, 40)
    y = (x[:, -10:, 0].mean(1) > 0).long() + (x[:, -10:, 1].mean(1) > 0).long()
    ok = True
    for model in (SmallLSTM(), SmallCNN()):
        train(model, x, y, "cuda", steps=3)  # warm up kernels
        cpu, t_cpu = train(model, x, y, "cpu")
        gpu, t_gpu = train(model, x, y, "cuda")
        gap = max(abs(a - b) for a, b in zip(cpu, gpu))
        ok &= gap < 1e-2 and gpu[-1] < gpu[0]
        print(f"{type(model).__name__}: loss {gpu[0]:.4f} -> {gpu[-1]:.4f}, max CPU/GPU gap {gap:.1e}, "
              f"ms/step CPU {1e3 * t_cpu:.1f} GPU {1e3 * t_gpu:.1f}")
    try:
        f = torch.compile(SmallCNN().to("cuda"))
        f(x.to("cuda")).sum().backward()
        print("torch.compile: works")
    except Exception as e:  # reported, not fatal: only speed depends on it
        print("torch.compile: FAILED:", type(e).__name__, str(e).strip().splitlines()[0][:200])
    raise SystemExit(0 if ok else "CPU and GPU disagree")


if __name__ == "__main__":
    main()
