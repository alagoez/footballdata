"""Reliability chart and interval coverage from outputs/calibration.json.
Run from the repository root:  python 09-scouting-system/plot_calibration.py  ->  outputs/calibration.png
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "outputs"
C = json.loads((OUT / "calibration.json").read_text())
STYLE = {"poisson": dict(color="#9a9a9a", marker="o", label="Poisson noise (version 4)"),
         "quasi": dict(color="#1f5fa8", marker="s", label="Estimated noise (version 5)")}


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})
    a1.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls="--", zorder=0)
    for v, st in STYLE.items():
        rel = C[v]["pooled_metrics"]["reliability"]
        a1.plot([r["predicted"] for r in rel], [r["observed"] for r in rel], color=st["color"], marker=st["marker"],
                lw=1.6, ms=5, label=f"{st['label']}, ECE {C[v]['pooled_metrics']['ece']:.3f}")
    a1.set(xlim=(0, 0.9), ylim=(0, 0.9), xlabel="Predicted P(top 5)", ylabel="Share actually in held-out top 5",
           title="Top-5 probabilities, 32 event metrics")
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    rows = sorted(C["quasi"]["metrics"], key=lambda r: r["cover80"])
    old = {(r["group"], r["name"]): r["cover80"] for r in C["poisson"]["metrics"]}
    y = range(len(rows))
    a2.axvline(0.8, color="#cccccc", lw=1, ls="--", zorder=0)
    a2.scatter([old[(r["group"], r["name"])] for r in rows], y, color=STYLE["poisson"]["color"], s=14, label="Poisson noise")
    a2.scatter([r["cover80"] for r in rows], y, color=STYLE["quasi"]["color"], marker="s", s=14, label="Estimated noise")
    for i, r in enumerate(rows):
        a2.plot([old[(r["group"], r["name"])], r["cover80"]], [i, i], color="#dddddd", lw=1, zorder=0)
    a2.set_yticks([])
    a2.set(xlim=(0.5, 0.9), xlabel="Share of held-out counts inside the 80% interval",
           title=f"80% intervals: mean coverage {C['poisson']['cover80']['mean']:.0%} -> {C['quasi']['cover80']['mean']:.0%}")
    a2.set_ylabel("event metric x position group (32)")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"SkillCorner open data, A-League 2024/25; {C['splits']} random 10/10 splits of the 20 open matches.",
             fontsize=7, color="#777777")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "calibration.png", dpi=200)


if __name__ == "__main__":
    main()
