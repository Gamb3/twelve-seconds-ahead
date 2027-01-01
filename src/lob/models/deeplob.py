"""DeepLOB (Zhang, Zohren & Roberts, arXiv:1808.03668).

variant="repo":  the network the authors released and Peri et al. compare with (143,907 parameters).
variant="paper": the filter counts of the paper (16 in the convolutions, 32 in the Inception block, about 60k).
In both, time convolutions are unpadded, so 100 snapshots become 82 steps for the LSTM.

Our hybrids replace the LSTM by a GateLSTM (`cell`) and standardise the inputs (`input_norm`). Features beyond the 40
of the book, such as order flow, skip the convolutions and join their output.
"""

import torch
from torch import nn

from .lstm import InputNorm
from .spectral import GateLSTM

BOOK = 40


def conv(c_in, c_out, kernel, act=nn.LeakyReLU, **kw):
    act = act(0.01) if act is nn.LeakyReLU else act()
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, **kw), act, nn.BatchNorm2d(c_out))


def block(c_in, c, kernel, act=nn.LeakyReLU, **kw):
    """One convolution across the book, then two along time."""
    return nn.Sequential(conv(c_in, c, kernel, act, **kw), conv(c, c, (4, 1), act), conv(c, c, (4, 1), act))


class DeepLOB(nn.Module):
    def __init__(self, features=BOOK, hidden=64, classes=3, variant="repo", cell="lstm", input_norm=False):
        super().__init__()
        c, ci = {"repo": (32, 64), "paper": (16, 32)}[variant]
        self.norm = InputNorm(features) if input_norm else nn.Identity()
        self.book = nn.Sequential(
            block(1, c, (1, 2), stride=(1, 2)),  # price with size
            block(c, c, (1, 2), nn.Tanh if variant == "repo" else nn.LeakyReLU, stride=(1, 2)),  # ask with bid
            block(c, c, (1, BOOK // 4)),  # all levels
        )
        self.short = nn.Sequential(conv(c, ci, 1), conv(ci, ci, (3, 1), padding="same"))
        self.long = nn.Sequential(conv(c, ci, 1), conv(ci, ci, (5, 1), padding="same"))
        self.pool = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)), conv(c, ci, 1))
        n = 3 * ci + features - BOOK
        self.lstm = nn.LSTM(n, hidden, batch_first=True) if cell == "lstm" else GateLSTM(n, hidden, gate=cell)
        self.fc = nn.Linear(hidden, classes)

    def forward(self, x):
        x = self.norm(x)
        extra = x[..., BOOK:]
        x = self.book(x[:, None, :, :BOOK])
        x = torch.cat([self.short(x), self.long(x), self.pool(x)], dim=1).squeeze(3).transpose(1, 2)
        x = self.lstm(torch.cat([x, extra[:, -x.shape[1] :]], dim=2))
        return self.fc((x[0] if isinstance(x, tuple) else x)[:, -1])

    def penalty(self):
        return self.lstm.penalty() if isinstance(self.lstm, GateLSTM) else 0.0
