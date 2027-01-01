"""BiNCTABL: bilinear normalisation followed by the C(TABL) network.

Tran et al., "Data normalization for bilinear structures in high-frequency financial time-series" (arXiv:2003.00598)
and "Temporal attention-augmented bilinear network for financial time-series data analysis" (arXiv:1712.00975).
As published it sees only the last 10 rows: 40x10 -> 60x10 -> 120x5 -> 3x1, 11,446 parameters.
"""

import torch
from torch import nn

from .inputs import BiN


def weight(rows, cols):
    return nn.Parameter(nn.init.xavier_uniform_(torch.empty(rows, cols)))


def max_norm(w, limit=10.0):
    return w * (limit / w.norm().clamp_min(limit))


class Bilinear(nn.Module):
    """Mixes features, then time. x: (batch, time, features)."""

    def __init__(self, f_in, f_out, t_in, t_out):
        super().__init__()
        self.over_features, self.over_time = weight(f_in, f_out), weight(t_out, t_in)
        self.bias = nn.Parameter(torch.zeros(t_out, f_out))

    def forward(self, x):
        return max_norm(self.over_time) @ (x @ max_norm(self.over_features)) + self.bias


class TemporalAttention(Bilinear):
    """A bilinear layer that weighs the time steps of each output feature by a softmax attention."""

    def __init__(self, f_in, f_out, t_in, t_out):
        super().__init__(f_in, f_out, t_in, t_out)
        self.attention = nn.Parameter(torch.full((t_in, t_in), 1 / t_in))  # its diagonal stays at 1 / t_in
        self.share = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("diagonal", torch.eye(t_in, dtype=torch.bool), persistent=False)

    def forward(self, x):
        x = x @ max_norm(self.over_features)
        w = self.attention.masked_fill(self.diagonal, 1 / len(self.attention))
        a = torch.softmax(w @ x, dim=1)
        share = self.share.clamp(0, 1)
        return max_norm(self.over_time) @ (share * x * a + (1 - share) * x) + self.bias


class BiNCTABL(nn.Module):
    def __init__(self, features=40, window=10, classes=3, dropout=0.1):
        super().__init__()
        self.window = window
        self.norm = BiN(features, window)
        self.body = nn.Sequential(
            Bilinear(features, 60, window, window), nn.ReLU(), nn.Dropout(dropout),
            Bilinear(60, 120, window, window // 2), nn.ReLU(), nn.Dropout(dropout),
            TemporalAttention(120, classes, window // 2, 1),
        )

    def forward(self, x):
        return self.body(self.norm(x[:, -self.window :])).squeeze(1)
