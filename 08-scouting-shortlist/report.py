"""Figures and the 2-page PDF for the scouting shortlist (run scouting.py first).
Run from the repository root:  python 08-scouting-shortlist/report.py
"""
from pathlib import Path
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
import scouting as S  # noqa: E402

OUT = HERE / "outputs"
RED, BLUE, GREY = "#C8102E", "#1D3C6E", "#BBBBBB"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def fig_shrinkage(d):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for r in d.itertuples():
        ax.plot([r.obr_matches, r.obr_matches], [r.behindrun_raw, r.behindrun_post], color="#999", lw=0.7)
    ax.scatter(d.obr_matches, d.behindrun_raw, s=14, color=GREY, label="Raw season rate", zorder=3)
    ax.scatter(d.obr_matches, d.behindrun_post, s=14, color=BLUE, label="After shrinkage", zorder=3)
    ax.axhline(np.average(d.behindrun_raw, weights=d.tip), color=RED, lw=0.8, ls="--")
    ax.text(d.obr_matches.max(), np.average(d.behindrun_raw, weights=d.tip) + 0.4, "league average", color=RED, fontsize=7, ha="right")
    ax.set_xlabel("Matches observed (off-ball run data)", fontsize=8)
    ax.set_ylabel("Runs in behind per 30 min of team possession", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("A player seen in one match is pulled hard towards the average", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "shrinkage.png", dpi=200)
    plt.close(fig)


def fig_shortlist(sl):
    top = sl.head(8).iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    a1.barh(top.name, top.p_top5, color=[RED if p >= 0.5 else GREY for p in top.p_top5])
    for i, r in enumerate(top.itertuples()):
        a1.text(r.p_top5 + 0.02, i, f"{r.p_top5:.0%}  (rank {r.rank_lo:.0f}–{r.rank_hi:.0f})", va="center", fontsize=7.5)
    a1.set_xlim(0, 1.45)
    a1.set_xlabel("Probability of being in the top five", fontsize=8)
    a1.tick_params(axis="y", labelsize=8)
    a1.set_title("Shortlist, with uncertainty", fontsize=9, loc="left")
    cols = [f"{k}_pct" for k in S.ALL]
    M = top[cols].to_numpy()
    im = a2.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a2.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 0.6 else "#222")
    short = {"behindrun": "Runs in\nbehind", "crossreceiverrun": "Cross-\nreceiver\nruns", "behindrun_dangerous": "Dangerous\nruns in\nbehind",
             "psv99": "PSV-99", "sprint_p90": "Sprint\ndistance\nper 90"}
    a2.set_xticks(range(len(cols)), [short[k] for k in S.ALL], fontsize=7)
    a2.set_yticks(range(len(top)), top.name, fontsize=8)
    a2.set_title("Percentile among A-League centre-forwards (5+ matches)", fontsize=9, loc="left")
    for ax in (a1,):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "shortlist.png", dpi=200)
    plt.close(fig)


def main():
    d, sl, summary = S.main()
    pool = d[d.phys_matches >= 5]
    fig_shrinkage(d)
    fig_shortlist(sl)
    s = summary
    raw = s["raw_top5_all_cf"]
    disp = s["dispersion_check"]
    top = sl.head(5)
    lo = float(top.iloc[0][[f"{k}_pct" for k in S.ALL]].min())
    cards = "".join(
        f"<tr><td><b>{r.name}</b></td><td>{r.team.replace(' Football Club', '').replace(' FC', '')}</td><td>{r.age:.1f}</td>"
        f"<td>{r.obr_matches:.0f} / {r.phys_matches:.0f}</td><td>{r.behindrun_post:.1f}</td><td>{r.behindrun_dangerous_post:.1f}</td>"
        f"<td>{r.crossreceiverrun_post:.1f}</td><td>{r.psv99:.1f}</td><td>{r.sprint_p90_post:.0f}</td><td><b>{r.p_top5:.0%}</b></td></tr>"
        for r in top.itertuples())
    css = (Path(HERE.parent / "07-opposition-report" / "build_pdf.py").read_text(encoding="utf-8").split('CSS = """')[1].split('"""')[0])
    raw_names = ", ".join(f"{r['name']} ({r['obr_matches']} match{'es' if r['obr_matches'] != 1 else ''})" for r in raw)
    p1 = f"""<div class="page">
<h1>Shortlist · direct centre-forward, 24 or younger</h1>
<div class="sub">A-League 2024/25 · SkillCorner open data (broadcast tracking, season aggregates) · {s['centre_forwards']} centre-forwards,
{s['with_5_matches']} with 5+ matches, {s['eligible_24_or_younger']} of them 24 or younger on 30 June 2025</div>
<h2>The brief</h2>
<p>A team that plays on the break wants a striker who attacks the space behind the last line, and who is young enough to improve and be sold on:
forwards peak around 25 (Dendir, 2016). The profile follows SkillCorner's "Direct Striker" archetype (Passarotti, 2025): runs in behind,
cross-receiver runs, peak speed and sprint distance, plus one quality term, runs in behind rated as dangerous.</p>
<h2>Shortlist</h2>
<table><tr><th>Player</th><th>Team</th><th>Age</th><th>Matches (runs / physical)</th><th>Runs in behind</th><th>of which dangerous</th>
<th>Cross-receiver runs</th><th>PSV-99 km/h</th><th>Sprint m per 90</th><th>P(top 5)</th></tr>{cards}</table>
<p style="font-size:8pt;color:#555">Run counts per 30 minutes of team possession (P30 TIP), after shrinkage. P(top 5): share of 4,000 draws, each with
the players' uncertain values and random weights over the five metrics, in which the player ranks in the top five.</p>
<img src="shortlist.png">
<div class="plan"><b>Reading it</b><ul>
<li><b>{top.iloc[0]['name']}</b> is in the top five in every draw: the most matches of the group, and at the {lo*100:.0f}th percentile or higher on all five metrics.</li>
<li><b>{top.iloc[1]['name']}</b> and <b>{top.iloc[2]['name']}</b> have strong numbers from only {top.iloc[1]['obr_matches']:.0f} and {top.iloc[2]['obr_matches']:.0f} matches;
their rank range is wide. Watch more of them before deciding.</li>
<li>The next step is video: the numbers say who runs in behind, not whether the timing and the finishing are good enough.</li>
</ul></div>
</div>"""
    p2 = f"""<div class="page">
<h2>Why not just sort the season table?</h2>
<img src="shrinkage.png" style="width:78%">
<p>Sorted raw, the top five centre-forwards of the season would be {raw_names}. Three of them were seen in one match. A season rate from one
match is mostly luck, so counts are shrunk towards the league average with an empirical-Bayes Gamma-Poisson model, in the spirit of Efron and
Morris (1975): the fewer matches, the stronger the pull. Sprint distance is shrunk the same way with a normal model, using the match-to-match
variation of sprint distance measured in the Premier League, a coefficient of variation of 30.8% (Gregson et al., 2010).</p>
<h2>What was checked, and what was not</h2>
<ul>
<li><b>Weights.</b> SkillCorner lists the metrics of the archetype but no weights. Every draw uses random weights, so the shortlist does not depend on one choice.</li>
<li><b>Comparison group.</b> Players are compared only with centre-forwards, as role-aware rankings do (Pappalardo et al., 2019), and per 30 minutes of their team's
possession, so a striker in a dominant team is not favoured.</li>
<li><b>Poisson assumption.</b> Checked on the four matches with event data: {disp['players']} players appear in more than one of them, which is too few to test it
(dispersion {disp['dispersion']:.2f}). With more matches, extra match-to-match variation would widen the rank ranges.</li>
<li><b>Data quality.</b> SkillCorner states that about 97% of player identities in its broadcast tracking are correct, and positions off screen are extrapolated
(06-skillcorner-broadcast measures how often that happens to defenders).</li>
<li><b>Not covered:</b> finishing, aerial ability, injuries, contract and cost. Those come from video, medical and the market.</li>
</ul>
<h2>Sources</h2><ul class="ref">
<li>SkillCorner open data, A-League 2024/25 season aggregates (MIT licence). Passarotti, L. (2025). Smarter Scouting: Profiling Players Beyond the Position Group: Strikers. SkillCorner.</li>
<li>Dendir, S. (2016). When do soccer players peak? A note. <i>Journal of Sports Analytics</i> 2(2), 89–105.</li>
<li>Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. <i>Journal of the American Statistical Association</i> 70, 311–319.</li>
<li>Gregson, W., Drust, B., Atkinson, G. & Di Salvo, V. (2010). Match-to-match variability of high-speed activities in Premier League soccer. <i>International Journal of Sports Medicine</i> 31(4), 237–242.</li>
<li>Pappalardo, L. et al. (2019). PlayeRank: data-driven performance evaluation and player ranking in soccer via a machine learning approach. <i>ACM TIST</i> 10(5), 59.</li>
</ul></div>"""
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{p1}{p2}</body></html>"
    src = OUT / "shortlist_report.html"
    src.write_text(html, encoding="utf-8")
    pdf = OUT / "shortlist_report.pdf"
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", src.as_uri()],
                   check=True, capture_output=True, timeout=120)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
