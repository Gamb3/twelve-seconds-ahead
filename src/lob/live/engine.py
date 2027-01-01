"""The live order book, the five trained models, and what the page shows of their inner workings."""

import json
from collections import deque

import numpy as np
import torch

from lob.data.bybit import LEVELS, MAX_AGE, SMOOTH, STEP, TICK, bybit_windows, classes, half_ticks, load_days, moves
from lob.data.bybit import SPLIT
from lob.data.fi2010 import ROOT
from lob.data.windows import WINDOW
from lob.models import build
from lob.models.inputs import mid_relative, order_flow

KS = (10, 50, 100)
RUNS = ROOT / "results" / "phase5"
CALIBRATION = ROOT / "results" / "live_calibration.json"
JOURNAL = ROOT / "results" / "live_trades.jsonl"
# Paper trades: 12.5 s horizon, opened when P(up) and P(down) are at least GAP apart. The gap is used and not the larger
# probability, because on the validation days trades with a probability of 50% or more lost 1.3 bp each (a high percentage
# mostly means a big move), while wider gaps did better. 0.26 gave about 3 trades an hour on the recorded test days.
GAP, TRADED = 0.26, 1  # least gap, index in KS
GROUPS = {  # columns of the 61 inputs
    "Price path": list(range(0, 40, 2)),
    "Buy orders waiting": list(range(3, 40, 4)),
    "Sell orders waiting": list(range(1, 40, 4)),
    "Change in buy orders": list(range(41, 60, 2)),
    "Change in sell orders": list(range(40, 60, 2)),
}


class LiveBook:
    """`data.bybit.rebuild`, one message at a time: feed() returns the finished rows as (ts, features, segment)."""

    def __init__(self, step=STEP, levels=LEVELS, tick=TICK):
        self.step, self.levels, self.tick = step, levels, tick
        self.bids, self.asks = {}, {}
        self.segment, self.last_u, self.last_ts, self.grid, self.usable = 0, None, None, None, False

    def _skip(self, until):
        self.grid = max(self.grid, -(-until // self.step) * self.step)

    def _emit(self, until):
        if not self.usable:
            return self._skip(until) or []
        rows, row = [], None
        while self.grid < until:
            if self.grid - self.last_ts > MAX_AGE:
                self._skip(until)
                break
            if row is None:
                a, b = sorted(self.asks)[: self.levels], sorted(self.bids, reverse=True)[: self.levels]
                if len(a) < self.levels or len(b) < self.levels:
                    self._skip(until)
                    break
                row = np.array([v for p, q in zip(a, b) for v in (p * self.tick, self.asks[p], q * self.tick, self.bids[q])],
                               np.float32)
            rows.append((self.grid, row, self.segment))
            self.grid += self.step
        return rows

    def feed(self, m):
        d, now = m["data"], m["ts"]
        if self.grid is None:
            self.grid = -(-now // self.step) * self.step
        rows = self._emit(now)
        if self.last_ts is not None and now - self.last_ts > MAX_AGE:
            self.segment += 1
        if m["type"] == "snapshot":
            self.segment += self.usable
            self.bids.clear()
            self.asks.clear()
            self.usable = True
        elif self.last_u is not None and d["u"] != self.last_u + 1:
            self.segment += self.usable
            self.usable = False
        for side, book in ((d["b"], self.bids), (d["a"], self.asks)):
            for price, size in side:
                p, s = round(float(price) / self.tick), float(size)
                if s:
                    book[p] = s
                else:
                    book.pop(p, None)
        self.last_u, self.last_ts = d["u"], now
        return rows


class Models:
    """The five seeds of the final sLSTM. Everything returned is computed from the networks themselves."""

    def __init__(self, folder=RUNS, name="slstm_flow"):
        paths = sorted(folder.glob(f"{name}_seed*/best.pt"))
        if not paths:
            raise SystemExit(f"no trained models in {folder}")
        self.nets = []
        for p in paths:
            net = build("slstm", inputs="mid+flow", classes=3 * len(KS))
            net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            self.nets.append(net.eval().requires_grad_(False))

    @staticmethod
    def _inputs(x):
        return torch.cat([mid_relative(x), order_flow(x)], dim=-1)

    def read(self, x):
        """x: the last 100 book rows. Returns the average probabilities (horizon, class), each model's lean P(up) - P(down)
        after every row it has read (model, row, horizon), and the 64 memory cells of the first model (cell, row) with
        each cell's share in its up-against-down score (cell, horizon)."""
        z = self._inputs(torch.from_numpy(x)[None])
        probs, leans = [], []
        with torch.no_grad():
            for i, net in enumerate(self.nets):
                g = net.model
                h = g.layers[0](g.norm(z))[0]
                p = g.fc(h).view(len(h), len(KS), 3).softmax(-1)
                probs.append(p[-1]), leans.append(p[..., 0] - p[..., 2])
                if i == 0:
                    w = g.fc.weight.view(len(KS), 3, -1)
                    memory, share = h.t(), (h[-1] * (w[:, 0] - w[:, 2])).t()
        return torch.stack(probs).mean(0).numpy(), torch.stack(leans).numpy(), memory.numpy(), share.numpy()

    def push(self, x, horizon):
        """How much each kind of input pushes the up-against-down score: gradient times input, averaged over the models.
        Inputs are standardised, so this is relative to an average moment. An approximation, not an exact split."""
        z, total = self._inputs(torch.from_numpy(x)[None]), 0
        for net in self.nets:
            g = net.model
            v = g.norm(z).detach().requires_grad_()
            out = g.fc(g.layers[0](v)[:, -1]).view(len(KS), 3)[horizon]
            total = total + (torch.autograd.grad(out[0] - out[2], v)[0] * v.detach()).sum((0, 1))
        total = (total / len(self.nets)).numpy()
        return {name: float(total[cols].sum()) for name, cols in GROUPS.items()}


def activity(mid):
    """How much the price has been moving: mean absolute one-second change over the last 100 rows, in bp. One value per
    row from the 100th on."""
    change = 1e4 * np.abs(mid[4:] / mid[:-4] - 1)
    total = np.r_[0.0, np.cumsum(change)]
    return (total[WINDOW - 4 :] - total[: -(WINDOW - 4)]) / (WINDOW - 4)


def calibrate(path=CALIBRATION):
    """Facts from recorded days, computed once: the label thresholds, how far the price moved after each outcome in
    quieter and busier markets (validation days), and how often the model was right at each confidence (test days)."""
    if path.exists():
        return json.loads(path.read_text())
    w, thresholds = bybit_windows(list(KS), ("train", "test"))
    w = w["test"]
    x, _, segment = load_days(SPLIT["val"])
    mid, out = half_ticks(x), {"thresholds": thresholds, "moves": [], "sure": []}
    a = np.r_[np.full(WINDOW - 1, np.nan), activity(mid)]
    out["busy"] = np.nanquantile(a, [0.2, 0.4, 0.6, 0.75, 0.87, 0.95]).tolist()
    level = np.searchsorted(out["busy"], a)
    level[np.isnan(a)] = -1
    for k, t in zip(KS, thresholds):
        m = moves(mid, segment, k)
        c = classes(m, t)
        out["moves"].append([[(1e4 * np.quantile(m[(c == j) & (level == b)], np.arange(0.01, 1, 0.02))).round(3).tolist()
                              for j in range(3)] for b in range(len(out["busy"]) + 1)])
    runs = sorted((ROOT / "results" / "final_test_phase5").glob("phase5__slstm_flow_seed*.npz"))
    data = [np.load(f) for f in runs]
    prob, y = np.mean([d["test_prob"] for d in data], 0), data[0]["test_y"]
    for i in range(len(KS)):
        ok = y[:, i] >= 0
        p, right = prob[ok, i].max(1), prob[ok, i].argmax(1) == y[ok, i]
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 13)))
        b = np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)
        n = np.bincount(b, minlength=len(edges) - 1)
        out["sure"].append([(np.bincount(b, p, len(n)) / n).round(4).tolist(), (np.bincount(b, right, len(n)) / n).round(4).tolist()])
    path.write_text(json.dumps(out))
    return out


def fan(prob, atoms, levels=np.arange(0.1, 0.91, 0.1)):
    """Quantiles of the coming move in bp: past moves after each outcome, weighted by the predicted probabilities."""
    values = np.concatenate([np.asarray(a) for a in atoms])
    weights = np.concatenate([np.full(len(a), p / len(a)) for a, p in zip(atoms, prob)])
    order = np.argsort(values)
    at = np.cumsum(weights[order]) - weights[order] / 2
    return np.interp(levels, at, values[order])


class Session:
    """Rows seen so far, the prediction made at each row, and how those predictions turned out."""

    def __init__(self, thresholds, keep=480):
        self.thresholds, self.rows = thresholds, deque(maxlen=keep)
        self.open = [deque() for _ in KS]  # predictions whose horizon has not passed yet
        self.score = [{"n": 0, "right": 0, "sided": 0, "sided_right": 0, "sided_flat": 0} for _ in KS]
        self.count = 0  # rows since the start, so that row number r is rows[r - count]

    def add(self, ts, row, segment):
        self.rows.append({"ts": ts, "x": row, "segment": segment, "mid": (float(row[0]) + float(row[2])) / 2, "prob": None})
        self.count += 1
        self._settle()

    def window(self):
        """The last 100 rows if they follow each other without a gap, else None."""
        last = list(self.rows)[-WINDOW:]
        if len(last) < WINDOW or last[0]["segment"] != last[-1]["segment"]:
            return None
        return np.stack([r["x"] for r in last])

    def unbroken(self):
        n = 0
        for r in reversed(self.rows):
            if r["segment"] != self.rows[-1]["segment"] or n == WINDOW:
                break
            n += 1
        return n

    def predict(self, prob):
        self.rows[-1]["prob"] = prob
        for i in range(len(KS)):
            self.open[i].append((self.count - 1, self.rows[-1]["segment"], self.rows[-1]["mid"], int(prob[i].argmax())))

    def _settle(self):
        """The same label as in training: the mean of the last 5 mid-prices up to row t+k against the one at t."""
        for i, k in enumerate(KS):
            while self.open[i] and self.open[i][0][0] + k <= self.count - 1:
                made, segment, mid, guess = self.open[i].popleft()
                if made + k != self.count - 1 or self.rows[-1]["segment"] != segment:
                    continue
                later = np.mean([self.rows[j]["mid"] for j in range(-SMOOTH, 0)])
                truth, s = int(classes(np.array([later / mid - 1]), self.thresholds[i])[0]), self.score[i]
                s["n"] += 1
                s["right"] += guess == truth
                if guess != 1:
                    s["sided"] += 1
                    s["sided_right"] += guess == truth
                    s["sided_flat"] += truth == 1


class PaperTrades:
    """Simulated trades: open one row after the signal at the ask (up) or bid (down), close a
    fixed number of rows later on the other side, one trade at a time. Nothing is sent to an exchange."""

    def __init__(self, journal=JOURNAL, gap=GAP, hold=KS[TRADED]):
        self.journal, self.gap, self.hold = journal, gap, hold
        self.signal, self.open, self.row, self.segment = None, None, -1, None
        self.closed = []
        if journal and journal.exists():
            self.closed = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]

    def on_row(self, ts, x, segment):
        """A new order-book row: fill what is due. A gap in the data cancels the trade, as its real outcome is unknown."""
        self.row += 1
        if segment != self.segment:
            self.signal = self.open = None
            self.segment = segment
        bid, ask = float(x[2]), float(x[0])
        if self.signal:
            side, lean = self.signal
            self.signal = None
            self.open = {"ts": ts, "side": side, "lean": lean, "entry": ask if side > 0 else bid, "row": self.row}
        elif self.open and self.row - self.open["row"] >= self.hold:
            t, self.open = self.open, None
            out = bid if t["side"] > 0 else ask
            t |= {"end": ts, "exit": out, "bp": 1e4 * t["side"] * (out / t["entry"] - 1)}
            del t["row"]
            self.closed.append(t)
            if self.journal:
                with open(self.journal, "a") as f:
                    f.write(json.dumps(t) + "\n")

    def on_prediction(self, prob):
        """The probabilities (up, stationary, down) made at the latest row."""
        lean = float(prob[0] - prob[2])
        if self.open is None and abs(lean) >= self.gap:
            self.signal = (1 if lean > 0 else -1, round(lean, 4))

    def view(self, last=40):
        n, dollars = len(self.closed), [t["bp"] * t["entry"] / 1e4 for t in self.closed]
        return {"gap": self.gap, "open": self.open and {**self.open, "left": (self.hold - self.row + self.open["row"]) / 4},
                "closed": self.closed[-last:], "n": n, "won": sum(d > 0 for d in dollars),
                "mean": sum(dollars) / n if n else 0}
