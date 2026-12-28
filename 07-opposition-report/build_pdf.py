"""Lay out the opposition report as a 4-page A4 PDF (HTML, printed by headless Microsoft Edge).
Numbers come from outputs/report_facts.json and team_matches.csv (report.py); nothing is typed in by hand
except the wording. Run from the repository root:  python 07-opposition-report/build_pdf.py
"""
from pathlib import Path
import json
import subprocess

import pandas as pd

HERE = Path(__file__).parent.resolve()
OUT = HERE / "outputs"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; color: #1a1a1a; font-size: 9.6pt; line-height: 1.38; }
h1 { font-size: 20pt; margin: 0 0 2mm 0; } h2 { font-size: 12.5pt; margin: 5mm 0 2mm 0; color: #C8102E; }
.sub { color: #555; font-size: 8.8pt; margin-bottom: 5mm; }
.page { page-break-after: always; } .page:last-child { page-break-after: auto; }
.keys { display: grid; grid-template-columns: 1fr; gap: 2.2mm; }
.key { border-left: 3px solid #C8102E; padding: 1mm 0 1mm 3mm; }
.key b { display: block; font-size: 10pt; }
.plan { background: #f3f4f6; padding: 3mm 4mm; margin-top: 3mm; }
.plan li { margin-bottom: 1.4mm; }
.note { font-size: 8pt; color: #555; border-top: 1px solid #ddd; padding-top: 2mm; margin-top: 4mm; }
img { width: 100%; margin: 1mm 0 2mm 0; }
table { border-collapse: collapse; font-size: 8.2pt; width: 100%; }
td, th { border-bottom: 1px solid #e3e3e3; padding: 1mm 1.5mm; text-align: left; }
.ref li { font-size: 8pt; margin-bottom: 1mm; }
"""


def ord_(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def main():
    f = json.loads((OUT / "report_facts.json").read_text())
    d = pd.read_csv(OUT / "team_matches.csv")
    pre = d[d.stage != "Final"]
    t = pre.groupby("team").mean(numeric_only=True)
    sp, en = t.loc["Spain"], t.loc["England"]
    rk = lambda col, asc=False: int(t[col].rank(ascending=asc)["Spain"])  # noqa: E731
    z = f["line_gap_by_zone"]["(60, 75]"]
    yam, nico = f["top_progressors"][0], f["top_progressors"][1]
    v = pd.DataFrame(f["validation"])
    held = v[v.scouting_better].metric.tolist()
    missed = v[~v.scouting_better].metric.tolist()

    p1 = f"""
<div class="page">
<h1>Spain · opposition report</h1>
<div class="sub">For England's staff, before the Euro 2024 final (14 July 2024) · built from Spain's six matches before the final ·
Hudl StatsBomb open data, events and 360 frames · tournament context: all 24 teams, matches before the final</div>
<h2>Five things to know</h2>
<div class="keys">
<div class="key"><b>1. They keep the ball and the territory.</b>{sp.pass_share:.0%} of the passes and {sp.field_tilt:.0%} of the final-third passes
in their matches ({ord_(rk('pass_share'))} and {ord_(rk('field_tilt'))} of 24). Against the four strongest opponents (Croatia, Italy, Germany, France)
their pass share falls to {f['strong_opponents_pass_share']:.0%}.</div>
<div class="key"><b>2. They press high and straight after losing the ball.</b>PPDA {sp.ppda:.1f}, the {ord_(f['ppda_rank_most_intense'])} most intense
press of 24 (England {en.ppda:.1f}); {sp.counterpressures:.0f} counterpressures a match ({ord_(rk('counterpressures'))}); {sp.high_turnovers:.1f}
high turnovers a match, {ord_(f['high_turnovers_rank'])} of 24.</div>
<div class="key"><b>3. Their back line stays close to the ball.</b>When the opponent passes with the ball 60–75 m from Spain's goal, the gap from
the ball to Spain's deepest defender is {z['spain']:.0f} m, against {z['others']:.0f} m for the other teams; their line then sits about
{z['spain_line_m']:.0f} m from goal ({z['spain_frames']} frames, so treat it as a tendency).</div>
<div class="key"><b>4. The danger comes from the two wingers.</b>{yam['name']} adds {yam['xt90']:.2f} xT per 90 and {nico['name']} {nico['xt90']:.2f},
well ahead of anyone else. {yam['name']} starts right and finishes most moves centrally; {nico['name']} works the left channel.</div>
<div class="key"><b>5. Their weak spot is dead balls.</b>{f['setpiece_share_of_xga']:.0%} of the non-penalty xG Spain conceded came from corners and
free kicks ({sp.setpiece_xg_against:.2f} of {sp.np_xg_against:.2f} a match).</div>
</div>
<div class="plan"><b>What it means for England</b><ul>
<li><b>Do not build short into their press.</b> Spain win the ball high often. England played {en.goal_kicks_short_pct:.0f}% of goal kicks short
before the final; going longer avoids giving Spain the turnovers they live on.</li>
<li><b>Run in behind on the release.</b> A line {z['spain_line_m']:.0f} m from goal leaves room behind it. The time to run is when the passer is free,
before the line can drop.</li>
<li><b>Give the full-backs help against {yam['name']} and {nico['name']}.</b> Most of Spain's threat starts with them; stop the isolations.</li>
<li><b>Earn corners and free kicks, and load them.</b> This is where Spain have given up the most.</li>
</ul></div>
<div class="note">Six matches is a small sample, and two opponents (Georgia, Albania) were far weaker. Team numbers vary a lot from one match to the next
(Liu et al., 2016), so counts such as high turnovers are less reliable than style measures such as press intensity. Page 4 checks every number
against the final, which was not used to write this page.</div>
</div>"""

    p2 = """
<div class="page">
<h2>Style: Spain and England against the tournament</h2>
<img src="profile.png">
<h2>In possession: who moves the ball into danger</h2>
<img src="progressors.png" style="width:82%">
<div class="note">xT: Expected Threat (Singh, 2018), fitted on five earlier tournaments in 02-value-models; credit for successful passes, crosses and
carries. Field tilt: the team's share of all final-third passes in the match. PPDA: StatsBomb definition, opponent passes in their own 60% per
defensive action outside the team's own 40%.</div>
</div>"""

    p3 = f"""
<div class="page">
<h2>Out of possession: the back line (360 frames)</h2>
<img src="line_gap.png" style="width:86%">
<p>At every opponent open-play pass with a 360 frame, the deepest visible outfield defender gives the line. A frame is used only when the camera
shows at least 5 m behind that defender; otherwise a deeper, unseen defender could be missed. Broadcast cameras miss the back line most when
the ball is far from it, which is why the 60–75 m zone has only {z['spain_frames']} Spain frames (see 06-skillcorner-broadcast for the same issue in
tracking data). In Metrica tracking data (03-tracking), a line close to the ball went with less attacker-controlled space behind it, so this
line is aggressive rather than careless: beating it needs timing, not volume.</p>
<h2>What Spain concede</h2>
<img src="xg_against.png" style="width:86%">
<div class="note">Corners and free kicks: shots in possessions that started from a corner or a free kick, and direct free kicks. Penalties excluded.</div>
</div>"""

    p4 = f"""
<div class="page">
<h2>Did the report hold? The held-out final</h2>
<img src="validation.png" style="width:88%">
<p>The final was kept out of everything above. For each of the {f['validation_total']} metrics, the forecast from scouting is Spain's six-match mean;
the forecast without scouting is the median team in the tournament. In units of the spread between teams, the scouting forecast missed by
{f['median_error_scouting_sd']:.2f} (median) against {f['median_error_no_scouting_sd']:.2f} without scouting, and was closer on
{f['validation_scouting_better']} of {f['validation_total']} metrics.</p>
<p><b>Held:</b> {', '.join(held)}. These are style measures built from many events per match.<br>
<b>Did not beat the no-scouting forecast:</b> {', '.join(missed)}. Most are small counts or shares that swing from match to match, so they should
be read as hints, not plans. Dead balls held up: {f['setpiece_share_of_xga_final']:.0%} of the xG Spain conceded in the final came from corners and free kicks.</p>
<h2>Sources</h2><ul class="ref">
<li>Hudl StatsBomb open data, Euro 2024 events and 360 frames; StatsBomb definitions of PPDA, high turnovers and counterpressure (Hudl glossary).</li>
<li>Bauer, P. & Anzer, G. (2021). Data-driven detection of counterpressing in professional football. <i>Data Mining and Knowledge Discovery</i> 35, 2009–2049.</li>
<li>Liu, H., Gómez, M.-Á., Gonçalves, B. & Sampaio, J. (2016). Technical performance and match-to-match variation in elite football teams. <i>Journal of Sports Sciences</i>.</li>
<li>Singh, K. (2018). Introducing Expected Threat (xT). karun.in.</li>
<li>Wright, C., Atkins, S. & Jones, B. (2012). An analysis of elite coaches' engagement with performance analysis services. <i>International Journal of Performance Analysis in Sport</i> 12(2), 436–451.</li>
</ul>
</div>"""

    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{p1}{p2}{p3}{p4}</body></html>"
    src = OUT / "spain_opposition_report.html"
    src.write_text(html, encoding="utf-8")
    pdf = OUT / "spain_opposition_report.pdf"
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", src.as_uri()],
                   check=True, capture_output=True, timeout=120)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
