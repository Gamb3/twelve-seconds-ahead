"""Draw the README's title card and charts, each for a light and a dark page, as SVG files with a clear background.

python scripts/evaluate/figures.py [card|labels|gates|coverage|confidence|longer ...]     all of them if none is named

They come from saved test results in results/. The card needs the order book of 18 December 2026 and the live page's models.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from lob.metrics import confusion, scores

R, DOCS = Path("results"), Path("docs")
THEMES = {
    "light": {"ink": "#1f2328", "ink2": "#59636e", "line": "#d1d9e0", "quiet": "#b3bbc4", "on": "#ffffff", "off": "#1f2328",
              "series": ("#257de0", "#f47230", "#00b894")},
    "dark": {"ink": "#f0f6fc", "ink2": "#9198a1", "line": "#3d444d", "quiet": "#5f6873", "on": "#ffffff", "off": "#ffffff",
             "series": ("#338ced", "#e76624", "#00a888")},
}
K, HORIZONS = (10, 50, 100), ("k = 10", "k = 50", "k = 100")


def f1(prob, y):
    return 100 * scores(confusion(y, prob.argmax(1)))["f1"]


def average(pattern):
    """Test probabilities averaged over the runs, and the labels."""
    runs = [np.load(f) for f in sorted(R.glob(pattern))]
    assert runs, pattern
    return np.mean([r["test_prob"] for r in runs], 0), runs[0]["test_y"]


def mean_f1(pattern):
    """Mean F1 of single runs."""
    return np.mean([f1(*average(str(f.relative_to(R)))) for f in sorted(R.glob(pattern))])


def stored_f1(sweep, model):
    return [100 * np.mean([json.loads((R / sweep / f"{model}_k{k}_seed{s}" / "result.json").read_text())["test"]["f1"] for s in range(3)])
            for k in K]


def tidy(ax, t, grid="y"):
    ax.patch.set_alpha(0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=t["ink2"], length=0)
    if grid:
        ax.grid(axis=grid, color=t["line"], lw=0.8), ax.set_axisbelow(True)


def legend(fig, t, names, colours, y=1.0):
    marks = [plt.Rectangle((0, 0), 1, 1, color=c, lw=0) for c in colours]
    fig.legend(marks, names, loc="upper left", bbox_to_anchor=(0.005, y), ncols=len(names), frameon=False, labelcolor=t["ink"],
               handlelength=0.9, handleheight=0.9, columnspacing=1.8, handletextpad=0.6, fontsize=12)


def labels_data():
    rule = {(r["labels"], r["k"]): 100 * r["f1"] for r in json.loads((R / "baselines.json").read_text()) if r["model"] == "past rule"}
    deeplob = [max(v) for v in zip(stored_f1("phase2", "deeplob"), stored_f1("phase2", "deeplob_paper"))]
    final = lambda arm: [f1(*average(f"final_test_phase4/{arm}_k{k}_seed*.npz")) for k in K]
    return (("The published labels", [rule["released", k] for k in K], deeplob, final("phase4r__slstm_flow")),
            ("Labels that cover only the future", [rule["future", k] for k in K],
             [mean_f1(f"final_test_phase4/phase4a__deeplob_k{k}_seed*.npz") for k in K], final("phase4b__slstm_flow")))


def labels(t, data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colours = (t["series"][1], t["quiet"], t["series"][0])
    for ax, (title, *sets) in zip(axes, data):
        tidy(ax, t)
        for i, (values, c) in enumerate(zip(sets, colours)):
            x = np.arange(3) + (i - 1) * 0.27
            ax.bar(x, values, 0.24, color=c)
            for a, v in zip(x, values):
                ax.text(a, v + 1.5, f"{v:.0f}", ha="center", color=t["ink"], fontsize=11)
        ax.set_title(title, loc="left", color=t["ink"], fontsize=13, pad=12)
        ax.set_xticks(range(3), HORIZONS), ax.set_ylim(0, 100), ax.set_yticks(range(0, 101, 25))
    axes[0].set_ylabel("F1", color=t["ink2"])
    legend(fig, t, ("Simple formula on past prices", "DeepLOB", "Our final model"), colours)
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    return fig


def gates_data():
    names = {"lstm": "LSTM", "lstm_wide": "LSTM, as large as the sLSTM", "lstm_ln": "LSTM with LayerNorm",
             "lstm_mlpgate": "Ordinary hidden layer in the gates", "slstm": "Spectral hidden layer (sLSTM)"}
    return {n: stored_f1("phase3", a) for a, n in names.items()}


def gates(t, data):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    colours = [t["quiet"]] * 3 + [t["series"][0]] * 2
    for i, ax in enumerate(axes):
        tidy(ax, t, None)
        values = [v[i] for v in data.values()]
        ax.barh(range(5), values, 0.56, color=colours)
        for y, v in enumerate(values):
            ax.text(v + 1, y, f"{v:.1f}", va="center", color=t["ink"], fontsize=11)
        ax.set_title(HORIZONS[i], loc="left", color=t["ink"], fontsize=13)
        ax.set_xlim(0, 54), ax.set_xticks([])
        ax.axvline(0, color=t["line"], lw=1)
    axes[0].set_yticks(range(5), list(data), color=t["ink"]), axes[0].invert_yaxis()
    legend(fig, t, ("No hidden layer in the gates", "Hidden layer in the gates"), (t["quiet"], t["series"][0]))
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
    return fig


def coverage_data():
    fi = [average(f"final_test_phase4/phase4b__slstm_flow_k{k}_seed*.npz") for k in K]
    prob, y = average("final_test_phase5d/phase5d__trades60_seed*.npz")
    share, out = np.linspace(0.01, 1, 100), []
    for title, sets in (("FI-2010, five Finnish stocks", fi), ("Bitcoin on Bybit", [(prob[:, i], y[:, i]) for i in range(3)])):
        lines = []
        for p, q in sets:
            p, q = p[q >= 0], q[q >= 0]
            right = np.cumsum((p.argmax(1) == q)[np.argsort(-p.max(1), kind="stable")]) / np.arange(1, len(q) + 1)
            lines.append(100 * right[(share * len(q)).astype(int) - 1])
        out.append((title, lines))
    return 100 * share, out


def coverage(t, data):
    share, panels = data
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (title, lines) in zip(axes, panels):
        tidy(ax, t)
        for values, c in zip(lines, t["series"]):
            ax.plot(share, values, color=c, lw=2, solid_capstyle="round")
        ax.set_title(title, loc="left", fontsize=13, color=t["ink"], pad=12)
        ax.set_xlabel("Share of cases answered, surest first (%)", color=t["ink2"])
        ax.set_xlim(0, 100), ax.set_ylim(30, 100)
    axes[0].set_ylabel("Right (%)", color=t["ink2"])
    legend(fig, t, ("k = 10, or 2.5 seconds", "k = 50, or 12.5 seconds", "k = 100, or 25 seconds"), t["series"])
    fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.9))
    return fig


def confidence_data():
    prob, y = average("final_test_phase5/phase5__slstm_flow_seed*.npz")
    ok = (y[:, 1] >= 0) & (prob[:, 1].argmax(1) != 1)  # 12.5 s, calls of up or down
    p, y = prob[ok, 1], y[ok, 1]
    call, sure, rows = p.argmax(1), p.max(1), []
    for a, b, name in ((0.33, 0.4, "below 40%"), (0.4, 0.45, "40 to 45%"), (0.45, 0.5, "45 to 50%"), (0.5, 1, "above 50%")):
        m = (sure >= a) & (sure < b)
        rows.append((name, int(m.sum()), [100 * v.mean() for v in (y[m] == call[m], y[m] == 1, y[m] == 2 - call[m])]))
    return rows


def confidence(t, data):
    fig, ax = plt.subplots(figsize=(10, 3.1))
    tidy(ax, t, None)
    colours = (t["series"][0], t["quiet"], t["series"][1])
    for i, (_, _, parts) in enumerate(data):
        left = 0
        for v, c in zip(parts, colours):
            ax.barh(i, v - 0.3, 0.6, left=left, color=c)
            dark_text = c == t["quiet"] and t["off"] != "#ffffff"
            ax.text(left + 1.2, i, f"{v:.0f}%", va="center", color=t["off"] if dark_text else t["on"], fontsize=11.5, weight="bold")
            left += v
    ax.set_yticks(range(len(data)), [n for n, _, _ in data], color=t["ink"]), ax.invert_yaxis()
    ax.set_ylabel("Confidence", color=t["ink2"]), ax.set_xticks([]), ax.set_xlim(0, 100)
    legend(fig, t, ("Right", "Little change", "Moved the other way"), colours)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return fig


def longer(t, data):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    tidy(ax, t)
    colours = t["series"][:2]
    for i, (key, c) in enumerate(zip(("latest", "average"), colours)):
        v, x = np.array(data[key]), np.arange(4) + (i - 0.5) * 0.3
        ax.bar(x, v[:, 0], 0.27, color=c)
        ax.errorbar(x, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=t["ink2"], elinewidth=1.2)
        for a, (r, low, high) in zip(x, v):
            ax.text(a, max(high, 0) + 0.002, f"{r:.3f}".replace("-", "−"), ha="center", color=t["ink"], fontsize=11)
    ax.axhline(0, color=t["ink2"], lw=0.8)
    ax.set_xticks(range(4), ("first 12 seconds", "13 s to 1 min", "1 to 5 min", "5 to 15 min"), color=t["ink"])
    ax.set_yticks((0, 0.05, 0.1)), ax.set_ylim(min(0, np.min([data["latest"], data["average"]]) - 0.004), 0.115)
    ax.set_ylabel("Correlation with the move", color=t["ink2"])
    legend(fig, t, ("Latest reading", "Average of recent readings"), colours)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def card_data(day="2026-12-18", search=40_000):
    """A real moment: 50 seconds of prices and the five models' forecast at the end of them. The one with the clearest lean
    among those of a few hours where the price had moved at least $20."""
    from lob.data.bybit import load_days
    from lob.live.engine import KS, Models, activity, calibrate, fan

    x, _, segment = load_days([day])
    (prob, _), w = average("final_test_phase5/phase5__slstm_flow_seed*.npz"), None
    nets, facts, mid = Models(), calibrate(), (x[:, 0].astype(float) + x[:, 2]) / 2
    best = None
    for end in range(200, search, 200):
        if segment[end] != segment[end - 199] or np.ptp(mid[end - 199 : end + 1]) < 20:
            continue
        p = nets.read(x[end - 99 : end + 1])[0]
        if best is None or abs(p[1, 0] - p[1, 2]) > best[0]:
            best = abs(p[1, 0] - p[1, 2]), end, p
    _, end, p = best
    level = int(np.searchsorted(facts["busy"], activity(mid[end - 99 : end + 1])[-1]))
    return mid[end - 199 : end + 1], [(k, fan(p[i], facts["moves"][i][level]) * mid[end] / 1e4) for i, k in enumerate(KS)]


def card(t, data):
    price, fans = data
    fig = plt.figure(figsize=(10, 2.5))
    back = fig.add_axes((0, 0, 1, 1))
    back.set_axis_off(), back.set_xlim(0, 10), back.set_ylim(0, 2.5)
    back.add_patch(FancyBboxPatch((0.03, 0.03), 9.94, 2.44, boxstyle="round,pad=0,rounding_size=0.14", fc="none", ec=t["line"], lw=1))
    back.text(0.42, 1.43, "Twelve Seconds Ahead", fontsize=27, color=t["ink"], va="center", weight="semibold")
    back.text(0.43, 0.93, "What an order book gives away about", fontsize=13.5, color=t["ink2"], va="center")
    back.text(0.43, 0.65, "the next move in price", fontsize=13.5, color=t["ink2"], va="center")
    ax = fig.add_axes((0.52, 0.1, 0.465, 0.8))
    ax.set_axis_off(), ax.patch.set_alpha(0)
    now, n = price[-1], len(price)
    ax.plot(np.arange(n) - n + 1, price, color=t["ink"], lw=1.8, solid_joinstyle="round")
    x = np.r_[0, [k for k, _ in fans]]
    paths = np.stack([np.full(9, now)] + [now + f for _, f in fans], 1)
    smooth = np.linspace(0, 100, 60)
    curve = [now + np.interp(np.sqrt(smooth), np.sqrt(x), p - now) for p in paths]  # moves grow about with the root of time
    for i in range(4):
        ax.fill_between(smooth, curve[i], curve[8 - i], color=t["series"][0], alpha=0.13, lw=0)
    ax.plot(smooth, curve[4], color=t["series"][0], lw=1.8)
    ax.plot(0, now, "o", color=t["series"][0], ms=8)
    ax.set_xlim(-n + 1, 104)
    return fig


CHARTS = {"card": (card_data, card), "labels": (labels_data, labels), "gates": (gates_data, gates), "coverage": (coverage_data, coverage),
          "confidence": (confidence_data, confidence), "longer": (lambda: json.loads((R / "longer.json").read_text()), longer)}

if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11.5, "svg.hashsalt": "lob"})
    for name in sys.argv[1:] or CHARTS:
        get, draw = CHARTS[name]
        data = get()
        if name not in ("card", "coverage"):
            print(name, json.dumps(data, default=float))
        for theme, t in THEMES.items():
            draw(t, data).savefig(DOCS / f"{name}-{theme}.svg", transparent=True, metadata={"Date": None})
            plt.close()
