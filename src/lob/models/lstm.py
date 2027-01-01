"""Recurrent and MLP classifiers. All take (batch, time, features) and return logits for up / stationary / down."""

from torch import nn

from .spectral import GateLSTM


class InputNorm(nn.Module):
    """BatchNorm over features, pooling batch and time."""

    def __init__(self, features):
        super().__init__()
        self.bn = nn.BatchNorm1d(features)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class MLP(nn.Module):
    def __init__(self, features=40, window=100, hidden=64, classes=3):
        super().__init__()
        self.norm = InputNorm(features)
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(features * window, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(self.norm(x))


class LSTM(nn.Module):
    def __init__(self, features=40, hidden=64, layers=1, classes=3):
        super().__init__()
        self.norm = InputNorm(features)
        self.lstm = nn.LSTM(features, hidden, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, classes)

    def forward(self, x):
        return self.fc(self.lstm(self.norm(x))[0][:, -1])


class GatedClassifier(nn.Module):
    """Stack of GateLSTM layers: the spectral LSTM and its ablations."""

    def __init__(self, features=40, hidden=64, layers=1, classes=3, gate="spectral", layer_norm=True):
        super().__init__()
        self.norm = InputNorm(features)
        self.layers = nn.ModuleList(
            GateLSTM(features if i == 0 else hidden, hidden, gate=gate, layer_norm=layer_norm) for i in range(layers)
        )
        self.fc = nn.Linear(hidden, classes)

    def forward(self, x):
        x = self.norm(x)
        for layer in self.layers:
            x = layer(x)
        return self.fc(x[:, -1])

    def penalty(self):
        return sum(layer.penalty() for layer in self.layers)
