"""One figure, three claims. Run after claims.py:  python 10-tactics-claims/plot_claims.py  ->  outputs/claims.png"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "outputs"
R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
INK, GREY, ACC = "#222222", "#9a9a9a", "#c0392b"


def err(ax, x, e, **kw):
    v, lo, hi = e["value"], e["lo"], e["hi"]
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="o", capsize=3, **kw)


fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))

# 09: shot hazard after open-play regains vs restarts
ax = axs[0]
H = R["transition"]["hazard"]
mid = np.arange(len(H), dtype=float)
labels = [f'{h["from"]}-{h["to"]}' for h in H]
for name, col, off in (("regain", ACC, -0.08), ("restart", GREY, 0.08)):
    for m, h in zip(mid, H):
        err(ax, m + off, h[name], color=col, ms=5)
    ax.plot(mid + off, [h[name]["value"] for h in H], color=col, lw=1,
            label="open-play regain" if name == "regain" else "throw-in / goal kick / free kick")
ax.axvspan(-0.5, 0.5, color="#eeeeee", zorder=0)
ax.text(0, ax.get_ylim()[1] * 0.95, "the guide's\n5-second window", ha="center", va="top", fontsize=8, color=INK)
ax.set_xticks(mid, labels)
ax.set_xlabel("seconds since the team won the ball")
ax.set_ylabel("shots per minute of possession still alive")
ax.set_title("09  Transition: danger peaks at 5-15 s, not 0-5 s", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")

# 05: rest defence, losses in the opponent half
ax = axs[1]
o = R["rest_defence"]["opp_half"]
err(ax, 0, o["p_under5"], color=ACC, ms=7)
err(ax, 1, o["p_5plus"], color=INK, ms=7)
ax.set_xticks([0, 1], [f'< 5 behind the ball\n(n={o["p_under5"]["n"]})', f'5+ behind the ball\n(n={o["p_5plus"]["n"]})'])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0, 0.16)
ax.set_ylabel("P(opponent shoots in its counter possession)")
lg = R["rest_defence"]["odds_ratio_per_player"]
ax.set_title("05  Rest defence: small gap, gone once ball position is held fixed", fontsize=10, loc="left")
ax.text(0.5, 0.145, f'difference +{100*o["diff"]["value"]:.1f} pp [{100*o["diff"]["lo"]:.1f}, {100*o["diff"]["hi"]:.1f}]\n'
        f'regression with ball x: odds ratio per extra player {lg["value"]:.2f} [{lg["lo"]:.2f}, {lg["hi"]:.2f}]',
        ha="center", va="top", fontsize=8)

# 01: attacking third, by the channel the pass was aimed at
ax = axs[2]
pa = R["half_spaces"]["per_attempt"]["attacking_third"]
co = R["half_spaces"]["completion"]["attacking_third"]
rc = R["half_spaces"]["attacking_third"]
chs = ["wide", "half-space", "centre"]
for i, ch in enumerate(chs):
    err(ax, i - 0.15, co[ch], color=GREY, ms=6, label="pass completed" if i == 0 else None)
    err(ax, i, rc[ch]["shot10"], color=INK, ms=6, label="shot within 10 s | completed" if i == 0 else None)
    err(ax, i + 0.15, pa[ch], color=ACC, ms=7, label="shot within 10 s | attempted" if i == 0 else None)
ax.set_xticks(range(3), [f"{c}\n({100*rc[c]['share']:.0f}% of receptions)" for c in chs])
ax.set_ylim(0, 1)
ax.set_ylabel("probability")
ax.set_title("01  Half-spaces: twice the wide danger, easier than the centre", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")

for ax in axs:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Testing a viral tactics guide (@sneakho_) on SkillCorner A-League open data: 20 matches, 3,998 team "
             "possessions. Bars: 90% intervals, 13-team cluster bootstrap.", fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / "claims.png", dpi=150)
print("saved", OUT / "claims.png")
