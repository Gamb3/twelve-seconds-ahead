"""Input transforms, applied to a window of raw book rows (batch, time, 40) before a network sees it.

Raw features are ask price, ask size, bid price, bid size for levels 1 to 10. Every transform uses only the window
itself, so nothing can leak from the future.

mid     prices in basis points from the last mid-price of the window, log sizes
window  every feature standardised over the window (loses the spread, the distances between levels and volatility)
scaled  like `mid`, but prices are divided by the window's mid-price volatility and log sizes standardised together
bin     the learned bilinear normalisation of BiNCTABL
ticks   written ticks<size>, e.g. ticks0.01: like `mid`, but distances from the row's own mid-price are in ticks. In basis
        points a tick grows as the price falls, which tells a network the price level, and that does not carry over to
        later days. The spread of "+flow" is in ticks too.
Adding "+flow" appends order flow per level and side (Cont, Kukanov & Stoikov's definition) and the spread. Adding
"+flow+trades" also appends executed trades on Bybit and Binance, which need the six columns of data/trades.py.
"""

import torch
from torch import nn

PRICES, SIZES = slice(0, 40, 2), slice(1, 40, 2)


def mid(x):
    return (x[..., 0] + x[..., 2]) / 2


def interleave(prices, sizes):
    """Back to the order price, size, price, size, ... that DeepLOB's convolutions rely on."""
    return torch.stack([prices, sizes], dim=-1).flatten(-2)


def mid_relative(x):
    prices = 1e4 * (x[..., PRICES] / mid(x)[:, -1:, None] - 1)
    return interleave(prices, x[..., SIZES].log())


def ticks(x, tick):
    now = mid(x)
    moves = 1e4 * (now / now[:, -1:] - 1)
    return interleave(moves[..., None] + (x[..., PRICES] - now[..., None]) / tick, x[..., SIZES].log())


def window_standardised(x, eps=1e-6):
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(eps)


def scaled(x):
    y = mid_relative(x)
    prices, sizes = y[..., PRICES], y[..., SIZES]
    volatility = mid(y).std(1).clamp_min(1.0)  # at least one basis point
    sizes = (sizes - sizes.mean((1, 2), keepdim=True)) / sizes.std((1, 2), keepdim=True).clamp_min(1e-3)
    return interleave(prices / volatility[:, None, None], sizes)


def order_flow(x, tick=None):
    """Size added minus size removed at each level since the previous row, on the ask and on the bid, relative to the
    level's mean size in the window; a level whose price moved counts as fully added or removed. Then the spread in
    basis points, or in ticks if `tick` is given. The first row of a window has no previous row and gets zero flow. Returns 21 features."""
    price, size = x[..., PRICES], x[..., SIZES]
    now, before = price[:, 1:], price[:, :-1]
    ask = torch.arange(20, device=x.device) % 2 == 0
    better = torch.where(ask, now < before, now > before)  # the level improved: its whole size is new
    worse = torch.where(ask, now > before, now < before)
    flow = size[:, 1:] * ~worse - size[:, :-1] * ~better
    flow = torch.asinh(flow / size.mean(1, keepdim=True))
    spread = x[..., 0] - x[..., 2]
    spread = 1e4 * spread / mid(x) if tick is None else spread / tick
    return torch.cat([nn.functional.pad(flow, (0, 0, 1, 0)), spread[..., None]], dim=-1)


def trades(x):
    """Seven features: volume bought and sold on Bybit, its last trade against the mid-price in bp, the same two volumes
    on Binance, Binance's price path in bp from its last value, and its gap to our mid-price against the window's mean."""
    t, now = x[..., 40:46], mid(x)
    volume = torch.log1p(10 * t[..., [0, 1, 3, 4]])
    own = (1e4 * (t[..., 2] / now - 1)).clamp(-20, 20)
    path, gap = 1e4 * (t[..., 5] / t[:, -1:, 5] - 1), 1e4 * (t[..., 5] / now - 1)
    return torch.cat([volume, torch.stack([own, path, gap - gap.mean(1, keepdim=True)], dim=-1)], dim=-1)


class BiN(nn.Module):
    """Bilinear normalisation (Tran et al., arXiv:2003.00598): a learned mix of standardising each feature over time
    and each row over features."""

    def __init__(self, features=40, window=100):
        super().__init__()
        self.scale_f, self.shift_f = nn.Parameter(torch.ones(features)), nn.Parameter(torch.zeros(features))
        self.scale_t, self.shift_t = nn.Parameter(torch.ones(window, 1)), nn.Parameter(torch.zeros(window, 1))
        self.mix = nn.Parameter(torch.full((2,), 0.5))

    def forward(self, x):
        over_time = window_standardised(x) * self.scale_f + self.shift_f
        over_features = (x - x.mean(2, keepdim=True)) / x.std(2, keepdim=True).clamp_min(1e-6) * self.scale_t + self.shift_t
        a, b = self.mix.clamp_min(0)
        return a * over_time + b * over_features


TRANSFORMS = {"raw": lambda x: x, "mid": mid_relative, "window": window_standardised, "scaled": scaled}


class WithInputs(nn.Module):
    """A network behind an input transform such as "mid" or "mid+flow"."""

    def __init__(self, inputs, make_model):
        super().__init__()
        self.kind, *extra = inputs.split("+")
        self.tick = None
        if self.kind.startswith("ticks"):
            self.kind, self.tick = "ticks", float(self.kind[5:])
        if extra not in ([], ["flow"], ["flow", "trades"]) or self.kind not in (*TRANSFORMS, "bin", "ticks"):
            raise ValueError(inputs)
        self.flow, self.trades = bool(extra), "trades" in extra
        self.bin = BiN() if self.kind == "bin" else None
        self.model = make_model(68 if self.trades else 61 if self.flow else 40)

    def forward(self, x):
        if self.tick:
            y = ticks(x, self.tick)
        else:
            y = self.bin(x) if self.bin else TRANSFORMS[self.kind](x)
        if self.flow:
            y = torch.cat([y, order_flow(x, self.tick)] + ([trades(x)] if self.trades else []), dim=-1)
        return self.model(y)

    def penalty(self):
        return self.model.penalty() if hasattr(self.model, "penalty") else 0.0
