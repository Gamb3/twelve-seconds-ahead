import sys
import lob, numpy as np
from concurrent.futures import ProcessPoolExecutor
from lob.data.windows import fi2010_windows
from lob.metrics import confusion, scores
from lob.models.baselines import *

M = ["lstm", "lstm_ln", "lstm_wide", "lstm_mlpgate", "slstm"]


def run(k):
    out = [f"===== k={k}"]
    w = fi2010_windows(k, "clean", "future")
    mid, last, y = numpy_windows(w["train"])
    h = k // 10
    rule = fit_past_rule(mid, y, h)
    # sign the rule settled on
    for part in ("val", "test"):
        m, l, yt = numpy_windows(w[part])
        g = w[part].segment
        segs = np.unique(g)
        rp = rule(m)
        mv = np.abs(past_move(m, h))
        Z = {(a, s): np.load(f"results/phase3/{a}_k{k}_seed{s}/predictions.npz") for a in M for s in range(3)}
        assert all((z[f"{part}_y"] == yt).all() for z in Z.values())
        pr = {q: z[f"{part}_prob"] for q, z in Z.items()}
        ll = {
            a: np.mean(
                [
                    [-np.log(np.clip(pr[a, s][np.arange(len(yt)), yt], 1e-9, 1))[g == t].mean() for t in segs]
                    for s in range(3)
                ],
                0,
            )
            for a in M
        }
        cm = lambda p: np.stack([confusion(yt[g == t], p[g == t]) for t in segs])
        C = {a: [cm(pr[a, s].argmax(1)) for s in range(3)] for a in M}
        C["rule"] = [cm(rp)]
        ens = cm(np.mean([pr["slstm", s] for s in range(3)], 0).argmax(1))
        C["slstm avg of 3"] = [ens]
        draws = np.random.default_rng(0).integers(len(segs), size=(1000, len(segs)))

        def st(a, met):
            pt = np.mean([scores(c.sum(0))[met] for c in C[a]])
            b = np.array([[scores(c[d].sum(0))[met] for d in draws] for c in C[a]]).mean(0)
            return 100 * pt, 100 * b

        R = {(a, met): st(a, met) for a in C for met in ("f1", "mcc")}
        out.append(
            f"-- {part} ({len(segs)} stock-days)  "
            + "  ".join(f"{a}: F1 {R[a, 'f1'][0]:.1f} MCC {R[a, 'mcc'][0]:.1f}" for a in C)
        )
        for a, b in [
            ("lstm", "slstm"),
            ("lstm_ln", "slstm"),
            ("lstm_wide", "slstm"),
            ("lstm_mlpgate", "slstm"),
            ("lstm", "lstm_ln"),
            ("lstm", "lstm_wide"),
            ("lstm_ln", "lstm_mlpgate"),
            ("rule", "slstm"),
            ("rule", "lstm_mlpgate"),
            ("rule", "lstm"),
            ("rule", "slstm avg of 3"),
        ]:
            t = ""
            for met in ("f1", "mcc"):
                d = R[b, met][1] - R[a, met][1]
                t += f" {met} {R[b, met][0] - R[a, met][0]:+.1f} [{np.percentile(d, 2.5):+.1f},{np.percentile(d, 97.5):+.1f}]"
            if a in ll and b in ll:
                t += f" loss {(ll[b] - ll[a]).mean():+.4f}, better on {(ll[b] < ll[a]).sum()}/{len(segs)} days"
            out.append(f"   {b} - {a}:{t}")
        n = len(yt) // 10
        top = lambda c, p: 100 * (p == yt)[np.argsort(-c, kind="stable")[:n]].mean()
        out.append(
            "   accuracy on surest 10%: "
            + "  ".join(f"{a} {np.mean([top(pr[a, s].max(1), pr[a, s].argmax(1)) for s in range(3)]):.1f}" for a in M)
            + f"  rule (largest moves) {top(mv, rp):.1f}"
        )
    return "\n".join(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        print("\n".join(p.map(run, (10, 50, 100))))
