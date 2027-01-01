"""LSTMs with configurable gate networks, including the spectral LSTM of Peri et al. (arXiv:2612.01811).

The paper builds each gate map from eigenvectors phi1, phi2 and eigenvalues l2, l3 (with l1 = 0):
    W21 = -l2 phi1,   W32 = phi2 l2 - l3 phi2,   W31 = (l3 phi2 - phi2 l2) phi1
    gates = LayerNorm(W31 z + W32 relu(W21 z)),   z = [x_t, h_{t-1}, 1]
Because W31 = -W32 phi1, this is exactly
    gates = LayerNorm(((l3 - l2) * phi2) (u - relu(-l2 u))),   u = phi1 z
i.e. a two-layer gate network whose hidden units have a learned kink. At l2 = 0 it is linear.
The LayerNorm is in the authors' code but not in the paper.
"""

import torch
from torch import nn


CHUNK = 10  # time steps per compiled call: compiling all 100 at once takes minutes, one by one gains little


def run_steps(gate, u_x, h, c, w_h, w_out, extra, norm_w, norm_b):
    """Advance the LSTM over the time steps in u_x (batch, time, units), the input part of the gate activations."""
    out = []
    for u in u_x.unbind(1):
        u = torch.addmm(u, h, w_h)
        if gate == "spectral":  # extra = l2
            u = (u - torch.relu(-extra * u)) @ w_out
        elif gate == "mlp":  # extra = output bias
            u = torch.addmm(extra, torch.relu(u), w_out)
        if norm_w is not None:
            u = nn.functional.layer_norm(u, (u.shape[1],), norm_w, norm_b)
        i, f, g, o = u.chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        out.append(h)
    return torch.stack(out, dim=1), h, c


class GateLSTM(nn.Module):
    """One LSTM layer, batch first, returning the hidden states of all time steps.

    gate: "linear"   standard LSTM gates
          "spectral" the SPARCS gates described above
          "mlp"      an ordinary two-layer ReLU gate network with the same shape as "spectral"
    """

    def __init__(self, input_size, hidden_size, gate="spectral", layer_norm=True, expansion=2):
        super().__init__()
        self.hidden_size, self.gate = hidden_size, gate
        n_in, n_out = input_size + hidden_size + 1, 4 * hidden_size
        n_mid = n_out if gate == "linear" else n_out * expansion
        self.input_size = input_size
        self.compiled_steps = None  # set by models.compile_if_useful
        self.w_in = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_mid, n_in)))
        if gate != "linear":
            self.w_out = nn.Parameter(nn.init.xavier_uniform_(torch.empty(n_out, n_mid)))
        if gate == "spectral":
            self.l2 = nn.Parameter(torch.zeros(n_mid))
            self.l3 = nn.Parameter(torch.ones(n_out))
        elif gate == "mlp":
            self.bias_out = nn.Parameter(torch.zeros(n_out))
        elif gate != "linear":
            raise ValueError(gate)
        self.norm = nn.LayerNorm(n_out) if layer_norm else nn.Identity()

    def forward(self, x):
        w_x, w_h, b = self.w_in.split([self.input_size, self.hidden_size, 1], dim=1)
        # The input part of every step is computed at once; only the recurrent part needs the loop.
        u_x = x @ w_x.t() + b.squeeze(1)
        w_out = extra = None
        if self.gate == "spectral":
            w_out, extra = ((self.l3[:, None] - self.l2) * self.w_out).t(), self.l2
        elif self.gate == "mlp":
            w_out, extra = self.w_out.t(), self.bias_out
        norm = (self.norm.weight, self.norm.bias) if isinstance(self.norm, nn.LayerNorm) else (None, None)
        h = c = x.new_zeros(x.shape[0], self.hidden_size)
        if self.compiled_steps is None or not torch.is_grad_enabled():  # evaluation uses other batch sizes
            return run_steps(self.gate, u_x, h, c, w_h.t(), w_out, extra, *norm)[0]
        out, rest = [], x.shape[1] % CHUNK
        if rest:  # uncompiled, so that every compiled call has the same shape
            y, h, c = run_steps(self.gate, u_x[:, :rest], h, c, w_h.t(), w_out, extra, *norm)
            out.append(y)
        for part in u_x[:, rest:].split(CHUNK, dim=1):
            y, h, c = self.compiled_steps(self.gate, part, h, c, w_h.t(), w_out, extra, *norm)
            out.append(y)
        return torch.cat(out, dim=1)

    def penalty(self):
        """l1 norm of the hidden eigenvalues, the paper's architecture-search regulariser."""
        return self.l2.abs().sum() if self.gate == "spectral" else self.w_in.new_zeros(())
