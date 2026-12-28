"""Write outputs/dashboard.html: a single-file scouting dashboard with the model output embedded (no server, no CDN).
Run from the repository root (after model.py):  python 09-scouting-system/build_dashboard.py
"""
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "outputs"

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scouting system · A-League 2024/25</title>
<style>
:root { --ink:#17202a; --mute:#6b7280; --line:#e5e7eb; --red:#C8102E; --blue:#1D3C6E; --soft:#f5f6f8; }
* { box-sizing:border-box; }
body { margin:0; font:14px/1.45 "Segoe UI", system-ui, sans-serif; color:var(--ink); background:#fff; }
header { padding:18px 24px 10px; border-bottom:1px solid var(--line); }
h1 { margin:0; font-size:20px; } .sub { color:var(--mute); font-size:12.5px; margin-top:3px; }
.controls { display:flex; flex-wrap:wrap; gap:14px; align-items:end; padding:12px 24px; background:var(--soft); border-bottom:1px solid var(--line); }
.controls label { font-size:11.5px; color:var(--mute); display:block; margin-bottom:3px; text-transform:uppercase; letter-spacing:.04em; }
select, input[type=search], input[type=number] { font:inherit; padding:5px 8px; border:1px solid #cfd4da; border-radius:6px; background:#fff; }
main { display:grid; grid-template-columns: minmax(520px, 1.25fr) 1fr; gap:0; }
section { padding:16px 24px; } section + section { border-left:1px solid var(--line); }
h2 { font-size:15px; margin:4px 0 10px; } h3 { font-size:13px; margin:16px 0 6px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th { text-align:left; font-weight:600; color:var(--mute); font-size:11.5px; border-bottom:1px solid var(--line); padding:6px 6px; cursor:pointer; white-space:nowrap; }
td { border-bottom:1px solid #f0f1f3; padding:6px; vertical-align:middle; }
tr.row:hover { background:#fafbfc; cursor:pointer; } tr.sel { background:#fdf1f3 !important; }
.bar { position:relative; height:10px; background:#eef0f3; border-radius:5px; width:110px; display:inline-block; vertical-align:middle; }
.bar > i { position:absolute; left:0; top:0; bottom:0; border-radius:5px; background:var(--red); }
.num { font-variant-numeric: tabular-nums; } .mute { color:var(--mute); }
.chip { display:inline-block; font-size:11px; padding:1px 7px; border-radius:10px; background:#eef2f7; color:var(--blue); margin-right:4px; }
.warn { color:#9a3412; } .metric { display:grid; grid-template-columns: 210px 1fr 70px; gap:8px; align-items:center; margin:5px 0; font-size:12.5px; }
.track { position:relative; height:14px; background:#eef0f3; border-radius:7px; }
.track > .fill { position:absolute; left:0; top:0; bottom:0; background:var(--blue); border-radius:7px; opacity:.85; }
.track > .mid { position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:#9ca3af; }
.note { font-size:12px; color:var(--mute); margin-top:8px; }
.sim a { color:var(--blue); text-decoration:none; margin-right:10px; cursor:pointer; } .sim a:hover { text-decoration:underline; }
.method table td, .method table th { font-size:12px; }
@media (max-width: 1000px) { main { grid-template-columns: 1fr; } section + section { border-left:0; border-top:1px solid var(--line); } }
</style></head><body>
<header><h1>Scouting system · A-League 2024/25</h1>
<div class="sub">SkillCorner open data (broadcast tracking, season aggregates). Ten role archetypes from SkillCorner's "Smarter Scouting" series ·
metrics shrunk for small samples · P(top 5) from 4,000 draws with random weights · players with 5+ matches are ranked.</div></header>
<div class="controls">
  <div><label>Role</label><select id="role"></select></div>
  <div><label>Max age</label><input id="age" type="number" min="16" max="40" value="40" style="width:70px"></div>
  <div><label>Min matches</label><input id="minm" type="number" min="5" max="30" value="5" style="width:70px"></div>
  <div><label>Search player or team</label><input id="q" type="search" placeholder="e.g. Goodwin" style="width:200px"></div>
  <div class="mute" id="count" style="font-size:12px"></div>
</div>
<main>
<section><h2 id="rtitle"></h2><div id="rinfo" class="note" style="margin-top:-4px;margin-bottom:8px"></div>
<table><thead><tr><th data-k="rank">#</th><th data-k="name">Player</th><th data-k="team">Team</th><th data-k="age">Age</th>
<th data-k="matches">Matches</th><th data-k="fit">Fit</th><th data-k="p">P(top 5)</th><th>Rank range</th></tr></thead><tbody id="tb"></tbody></table></section>
<section id="detail"><h2>Select a player</h2><p class="mute">Click a row to see the profile, the uncertainty behind it and similar players.</p></section>
</main>
<section class="method" style="border-top:1px solid var(--line)"><h2>How to read it</h2><div id="method"></div></section>
<script>
const DATA = __DATA__;
const CLIPS = __CLIPS__;
const M = DATA.meta, P = DATA.players, byId = Object.fromEntries(P.map(p => [p.id, p]));
const roleSel = document.getElementById('role');
Object.entries(M.roles).forEach(([k, v]) => { const o = document.createElement('option'); o.value = k; o.textContent = `${k} (${v.group})`; roleSel.appendChild(o); });
roleSel.value = 'Direct striker';
let sortK = 'p', sortDir = -1, selected = null;
const ord = n => { n = Math.round(n); const t = n % 100, u = n % 10; return n + ((t >= 11 && t <= 13) ? 'th' : u === 1 ? 'st' : u === 2 ? 'nd' : u === 3 ? 'rd' : 'th'); };
const fmt = (x, d=2) => x === null || x === undefined ? '–' : Number(x).toFixed(d);
function rows() {
  const role = roleSel.value, g = M.roles[role].group, maxAge = +document.getElementById('age').value,
        minm = +document.getElementById('minm').value, q = document.getElementById('q').value.toLowerCase();
  let r = P.filter(p => p.group === g && p.ranked && p.matches >= minm && (p.age === null || p.age <= maxAge) &&
                   (!q || p.name.toLowerCase().includes(q) || p.full_name.toLowerCase().includes(q) || p.team.toLowerCase().includes(q)));
  r = r.map(p => ({ p, fit: p.roles[role].fit, pr: p.roles[role].p_top5, lo: p.roles[role].lo, hi: p.roles[role].hi }));
  const byFit = (a, b) => (b.pr - a.pr) || ((b.fit ?? -9) - (a.fit ?? -9));
  const key = { name: x => x.p.name, team: x => x.p.team, age: x => x.p.age, matches: x => x.p.matches, fit: x => x.fit ?? -9 }[sortK];
  if (sortK === 'p' || sortK === 'rank') r.sort((a, b) => byFit(a, b) * (sortK === 'p' ? -sortDir : sortDir));
  else r.sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * sortDir);
  return r;
}
function render() {
  const role = roleSel.value, R = M.roles[role];
  document.getElementById('rtitle').textContent = `${role} · ${R.group}`;
  const evm = R.metrics.filter(m => m.source === 'events').length;
  document.getElementById('rinfo').innerHTML = `SkillCorner archetype: ${R.archetype} · ${R.metrics.length} metrics behave like <b>${R.effective_metrics}</b> independent ones` +
    (evm ? ` · ${evm} from the 20-match event data` : '') + (R.effective_metrics < 1.5 ? ` · <span class="warn">this role mostly measures one thing</span>` : '');
  const r = rows(); document.getElementById('count').textContent = `${r.length} players`;
  const ranked = [...r].sort((a, b) => b.pr - a.pr || (b.fit ?? 0) - (a.fit ?? 0)); const rk = new Map(ranked.map((x, i) => [x.p.id, i + 1]));
  document.getElementById('tb').innerHTML = r.map(x => `<tr class="row ${x.p.id === selected ? 'sel' : ''}" data-id="${x.p.id}">
    <td class="num mute">${rk.get(x.p.id)}</td><td><b>${x.p.name}</b></td><td>${x.p.team}</td><td class="num">${fmt(x.p.age, 1)}</td>
    <td class="num">${x.p.matches}</td><td class="num">${fmt(x.fit)}</td>
    <td><span class="bar"><i style="width:${(x.pr * 100).toFixed(0)}%"></i></span> <span class="num">${(x.pr * 100).toFixed(0)}%</span></td>
    <td class="num mute">${fmt(x.lo, 0)}–${fmt(x.hi, 0)}</td></tr>`).join('');
  document.querySelectorAll('tr.row').forEach(tr => tr.onclick = () => show(tr.dataset.id));
  if (selected && byId[selected] && byId[selected].group === R.group) show(selected, false);
}
function show(id, rerender = true) {
  selected = id; const p = byId[id], g = M.groups[p.group];
  const roles = g.roles.map(r => { const v = p.roles[r]; return `<div style="margin:3px 0"><span class="chip">${r}</span> fit ${fmt(v.fit)} ·
     P(top 5) ${v.p_top5 === null ? '–' : (v.p_top5 * 100).toFixed(0) + '%'} · rank ${fmt(v.lo, 0)}–${fmt(v.hi, 0)}</div>`; }).join('');
  const mets = g.metrics.map(m => { const v = p.metrics[m], meta = M.metrics[m], disc = g.discrimination[m];
    const pc = v.pct === null ? null : v.pct * 100;
    const hyb = g.hybrid && g.hybrid[m] ? `prior from ${M.metrics[g.hybrid[m]].label.toLowerCase()} · ` : '';
    const rel = (meta.kind.startsWith('ev') ? 'event data · ' : '') + hyb + (disc === null ? 'season peak' : `reliability ${disc.toFixed(2)}`);
    return `<div class="metric"><div>${meta.label}<div class="mute" style="font-size:11px">${rel}${disc !== null && disc < 0.5 ? ' · <span class="warn">mostly noise</span>' : ''}</div></div>
      <div class="track"><div class="fill" style="width:${pc ?? 0}%"></div><div class="mid"></div></div>
      <div class="num" title="raw ${fmt(v.raw)} · shrunk ${fmt(v.post)} ± ${fmt(v.sd)}">${pc === null ? '–' : ord(pc)}<div class="mute" style="font-size:11px">${fmt(v.post)}${v.raw !== null && v.post !== null && Math.abs(v.raw - v.post) > 0.05 * Math.abs(v.raw || 1) ? ` <span title="raw value">(raw ${fmt(v.raw)})</span>` : ''}</div></div></div>`; }).join('');
  const val = Object.entries(p.value || {}).map(([m, v]) => { const meta = M.metrics[m], rel = g.value_reliability[m], pc = v.pct === null || (rel !== null && rel < 0.05) ? null : v.pct * 100;   // no between-player signal: no percentile
    return `<div class="metric"><div>${meta.label}<div class="mute" style="font-size:11px">${m === 'xt_added' ? 'grid from project 02, StatsBomb data' : "SkillCorner's own model"} · reliability ${rel === null ? '–' : rel.toFixed(2)}${rel !== null && rel < 0.5 ? ' · <span class="warn">mostly noise</span>' : ''}</div></div>
      <div class="track"><div class="fill" style="width:${pc ?? 0}%"></div><div class="mid"></div></div>
      <div class="num">${pc === null ? '–' : ord(pc)}<div class="mute" style="font-size:11px">${fmt(v.post, 3)} ± ${fmt(v.sd, 3)}</div></div></div>`; }).join('');
  const pid = id.split('-')[0], clip = CLIPS[pid];
  const clipHtml = clip ? `<h3>Best xT action in the tracking data</h3><div class="mute" style="font-size:12px">${clip.label} · period ${clip.period}, ${clip.clock} · xT added ${clip.xt.toFixed(3)} · ends in ${clip.end.replace('_', ' ')} ·
      ${(clip.detected * 100).toFixed(0)}% of positions seen on screen, hollow = extrapolated</div>
      <canvas id="pitch" width="480" height="318" style="margin-top:6px;border-radius:6px;background:#f3f7f2;max-width:100%"></canvas>
      <div><button id="play" style="font:inherit;font-size:12px;padding:3px 10px">Pause</button> <span class="mute" style="font-size:11.5px">orange ring: ${p.name} · blue: his team, attacking right · red: opponents · shaded bar: his possession</span></div>`
    : `<h3>Tracking clip</h3><p class="mute">No clip: this player is not in the four matches with open tracking data, or had no possession that added xT.</p>`;
  const sim = p.similar.map(s => byId[s]).filter(Boolean).map(s => `<a data-id="${s.id}">${s.name} <span class="mute">(${s.team})</span></a>`).join('');
  document.getElementById('detail').innerHTML = `<h2>${p.full_name}</h2>
    <div class="mute">${p.team} · ${p.group} · age ${fmt(p.age, 1)} · ${p.matches} matches with physical data ·
      event data: ${p.event_matches ? `${p.event_matches} match${p.event_matches > 1 ? 'es' : ''}, ${p.event_tip.toFixed(0)} min in possession` : '<span class="warn">none, event metrics sit at the league prior</span>'}</div>
    <h3>Role fit</h3>${roles}<h3>Profile (percentile among ${p.group.toLowerCase()}s with ${M.min_matches}+ matches; value after shrinkage)</h3>${mets}
    <h3>Value added (headline metrics, not part of the role fit)</h3>${val}
    ${clipHtml}
    <h3>Most similar players</h3><div class="sim">${sim || '–'}</div>
    <p class="note">Similarity: cosine of the shrunk profile within the position group, each metric weighted by its reliability. Hover a value to see raw and shrunk numbers.</p>`;
  document.querySelectorAll('.sim a').forEach(a => a.onclick = () => { const t = byId[a.dataset.id]; if (t.group !== M.roles[roleSel.value].group) roleSel.value = g.roles[0]; show(a.dataset.id); });
  if (clip) animate(clip);
  if (rerender) render();
}
let timer = null;
function animate(c) {
  if (timer) clearInterval(timer);
  const cv = document.getElementById('pitch'), x = cv.getContext('2d'), W = cv.width, H = cv.height, k = W / 1050;
  const X = v => W / 2 + v * k, Y = v => H / 2 - v * k;
  let i = 0, playing = true;
  document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
  function pitch() {
    x.clearRect(0, 0, W, H); x.strokeStyle = '#c9d6c6'; x.lineWidth = 1;
    x.strokeRect(1, 1, W - 2, H - 2); x.beginPath(); x.moveTo(W / 2, 0); x.lineTo(W / 2, H); x.stroke();
    x.beginPath(); x.arc(W / 2, H / 2, 91.5 * k, 0, 7); x.stroke();
    [[-1, 0], [1, W]].forEach(([s, e]) => { x.strokeRect(s < 0 ? 1 : W - 165 * k - 1, H / 2 - 201.6 * k, 165 * k, 403.2 * k); x.strokeRect(s < 0 ? 1 : W - 55 * k - 1, H / 2 - 91.6 * k, 55 * k, 183.2 * k); });
  }
  function frame() {
    pitch(); const f = c.f[i], d = c.d[i];
    c.ids.forEach((_, j) => { if (f[2 * j] === null) return; const seen = d[j] === '1';
      x.beginPath(); x.arc(X(f[2 * j]), Y(f[2 * j + 1]), j === c.me ? 6 : 4.5, 0, 7);
      const col = c.mate[j] ? '#1D3C6E' : '#C8102E'; x.lineWidth = 1.6; x.strokeStyle = col;
      if (seen) { x.fillStyle = col; x.fill(); } else { x.fillStyle = '#ffffff'; x.fill(); x.stroke(); }
      if (j === c.me) { x.beginPath(); x.arc(X(f[2 * j]), Y(f[2 * j + 1]), 10, 0, 7); x.strokeStyle = '#f08c00'; x.lineWidth = 2.5; x.stroke(); } });
    const b = c.b[i]; if (b) { x.beginPath(); x.arc(X(b[0]), Y(b[1]), 3, 0, 7); x.fillStyle = '#111'; x.fill(); }
    const n = c.f.length, bx = 8, bw = W - 16; x.fillStyle = '#e3e7ea'; x.fillRect(bx, H - 10, bw, 4);
    x.fillStyle = '#f5c27a'; x.fillRect(bx + bw * c.start / n, H - 10, bw * Math.max(c.stop - c.start, 1) / n, 4);
    x.fillStyle = '#17202a'; x.fillRect(bx + bw * i / n - 1, H - 13, 2, 10);
  }
  frame();
  timer = setInterval(() => { if (!document.getElementById('pitch')) return clearInterval(timer); if (playing) { i = (i + 1) % c.f.length; frame(); } }, 100);
}
function method() {
  const rel = Object.entries(M.groups).map(([g, v]) => `<tr><td><b>${g}</b></td><td>${v.n} (${v.n_ranked} ranked)</td><td>${
    v.metrics.map(m => v.discrimination[m] === null ? '' : `${M.metrics[m].label}: <span class="${v.discrimination[m] < 0.5 ? 'warn' : ''}">${v.discrimination[m].toFixed(2)}</span>`).filter(Boolean).join(' · ')}</td><td>${
    v.redundant.map(r => `${M.metrics[r.a].label} ~ ${M.metrics[r.b].label} (${r.rho})`).join('<br>') || '–'}</td></tr>`).join('');
  const prox = Object.entries(M.groups).flatMap(([g, v]) => v.proxy_validity.map(x => `<tr><td>${g}</td><td>${M.metrics[x.proxy].label}</td><td>${M.metrics[x.real].label}</td>
    <td class="num">${x.n}</td><td class="num">${x.rho.toFixed(2)}</td><td class="num">${x.rho_corrected === null ? '<span class="mute">real metric too noisy</span>' : `<b class="${x.rho_corrected < 0.5 ? 'warn' : ''}">${x.rho_corrected.toFixed(2)}</b>`}</td></tr>`)).join('');
  document.getElementById('method').innerHTML = `
  <p><b>Shrinkage.</b> A player seen in few matches is pulled towards the average of his position (empirical Bayes, Efron &amp; Morris 1975): run and pass counts with a Gamma-Poisson model per 30 minutes of team possession,
  physical per-match averages with a normal model using published match-to-match variation (Gregson et al. 2010: 16.2% for high-speed running, 30.8% for sprint distance). Season peaks (PSV-99, time to sprint) are not shrunk.</p>
  <p><b>Fit and uncertainty.</b> Fit is the mean z-score of the role's metrics, in units of the estimated spread of true values between players. P(top 5) is the share of ${M.draws.toLocaleString()} draws, each with uncertain values and random weights, in which the player ranks in the top five of his position group.</p>
  <p><b>Reliability and redundancy</b> follow Franks et al. (2016): reliability is the share of the spread between players that is not sampling noise; pairs with Spearman ρ ≥ 0.7 carry nearly the same information.</p>
  <table><tr><th>Group</th><th>Players</th><th>Reliability per metric</th><th>Redundant pairs</th></tr>${rel}</table>
  <p><b>Event metrics.</b> SkillCorner metrics missing from the season aggregates (possession phases, on-ball engagements, carries at speed, forward momentum, tight receptions, line-breaking options and passes, passes to run types, runs in transition)
  are built from the dynamic events of the 20 open matches: a median of about 2 matches per player. A player without event coverage keeps the league prior for those metrics, with its full uncertainty, so they neither help nor hurt him beyond widening his rank range.</p>
  <h3>Hybrid priors: tested on held-out matches, with the leak removed</h3>
  <p>A season stand-in may set the prior of an event metric (empirical Bayes with a covariate, negative-binomial likelihood). The season totals already contain the 20 open matches, so the stand-in is rebuilt match by match and the held-out
  matches are taken out of it. The test is repeated over 200 random 10/10 splits of the matches, and the gain is resampled by team for a 90% interval. A stand-in is used only if it can be cleaned this way and the lower end of its interval is above zero.
  Physical stand-ins cannot be rebuilt from event data and are not eligible.</p>
  <table><tr><th>Group</th><th>Event metric</th><th>Stand-in</th><th>Gain, leak left in</th><th>Gain, leak removed</th><th>Used</th></tr>${(M.hybrid || []).map(h => {
    const f = r => r ? `${r.gain.toFixed(2)} <span class="mute">[${r.lo.toFixed(1)}, ${r.hi.toFixed(1)}]</span>` : '<span class="mute">cannot be cleaned</span>';
    return `<tr><td>${h.group}</td><td>${M.metrics[h.metric].label}</td><td>${M.metrics[h.standin].label}</td><td class="num">${f(h.leaky)}</td><td class="num">${f(h.minus_test)}</td>
    <td>${h.adopted ? '<b>yes</b>' : '<span class="mute">no</span>'}</td></tr>`; }).join('')}</table>
  <p class="note">Version 3 used one split with the leak left in and kept 9 of these 25 stand-ins; version 4 keeps one.</p>
  <h3>Are the intervals calibrated?</h3>
  <p>Tested on held-out matches (200 random 10/10 splits, 32 event metrics): with Poisson noise, 80% intervals held only 72% of held-out counts, and top-5 calls at 0.84 came true half the time. Players vary more from match to match than Poisson
  counts, so the model now estimates that noise per metric (quasi-likelihood dispersion, 1.0 to 4.5). With it, 80% intervals hold 77%, the calibration error of P(top 5) falls from 0.047 to 0.015, and the observed rank falls inside the 80% rank range 83% of the time.
  The highest probabilities are still somewhat too high. Season and physical metrics have no per-match data and cannot be tested this way.</p>
  <h3>Value added: xT and SkillCorner EPV</h3>
  <p>xT added uses the expected-threat grid fitted in project 02 on StatsBomb open data (Singh, 2018), applied to every player possession: carry from start to end, plus successful passes from release to reception. It was not refitted on A-League data (about 500 shots in 20 matches is too few).
  SkillCorner's EPV added is the net possession value in its own events. Both are per 30 minutes in possession and shrunk with a normal model whose match-to-match variance is estimated from the 20 matches. Agreement between the two (Spearman, players with 5+ matches and 60+ event minutes):
  ${Object.entries(M.groups).map(([g, v]) => v.value_rho ? `${g} ${v.value_rho.rho.toFixed(2)} (n ${v.value_rho.n})` : '').filter(Boolean).join(' · ')}. Reliability is low at 2 matches per player, so treat both as context, not as a ranking.</p>
  <h3>Did the version-1 stand-ins track the real metrics?</h3><table><tr><th>Group</th><th>Stand-in (season data)</th><th>Real metric (20 matches)</th><th>Players</th><th>Spearman ρ</th><th>Corrected for noise</th></tr>${prox}</table>
  <p class="note">Corrected: ρ divided by the root of both reliabilities (Spearman's correction for attenuation), shown only when both are at least 0.3. Samples are small (8–20 players), so treat single values loosely.</p>
  <p class="note">Limits: one league and one season; no outcome data, so the model ranks profiles, it does not predict success. Off-screen positions are extrapolated by SkillCorner (about 97% of identities correct, per SkillCorner).
  Sources: SkillCorner open data and "Smarter Scouting" series (2025); Efron &amp; Morris (1975, JASA); Gregson et al. (2010, Int J Sports Med); Franks et al. (2016, JQAS); Pappalardo et al. (2019, ACM TIST).</p>`;
}
document.querySelectorAll('th[data-k]').forEach(th => th.onclick = () => { const k = th.dataset.k; sortDir = sortK === k ? -sortDir : (['name', 'team'].includes(k) ? 1 : -1); sortK = k; render(); });
['role', 'age', 'minm', 'q'].forEach(id => document.getElementById(id).addEventListener('input', () => { if (id === 'role') selected = null; render(); }));
method(); render();
</script></body></html>"""


def main():
    data = (OUT / "scouting.json").read_text(encoding="utf-8")
    clips = (OUT / "clips.json").read_text(encoding="utf-8") if (OUT / "clips.json").exists() else "{}"
    (OUT / "dashboard.html").write_text(TEMPLATE.replace("__DATA__", data).replace("__CLIPS__", clips), encoding="utf-8")
    print(f"saved {OUT / 'dashboard.html'}")


if __name__ == "__main__":
    main()
