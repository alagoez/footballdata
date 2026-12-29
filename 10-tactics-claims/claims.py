"""Testing three claims from a viral tactics guide against SkillCorner A-League open data (20 matches).

Guide: "How Modern Football Actually Works" by @sneakho_ (6 pages, 9 off-ball mechanics). It is a coaching text,
not a study. This script tests the three claims our data can test most directly:

  09  "The first 5 seconds after winning the ball are the window."      -> shot hazard by time since an open-play regain,
                                                                          and counter-press regains (within 5 s of losing it)
  05  "Rest defence (3+2 behind the ball) stops the counter."            -> players behind the ball when possession is lost
                                                                          vs the opponent's chance of a shot on the counter
  01  "Half-spaces expose every defence."                                -> what happens after a reception, by channel

Unit: the team possession (a run of player possessions by one team, SkillCorner `first_player_possession_in_team_possession`).
Outcome: a shot in that team possession (end_type == "shot"; SkillCorner open data has no xG per shot).
Uncertainty: 90% intervals from a cluster bootstrap over the 13 teams (2,000 resamples), because possessions of one team are
not independent. Event coordinates are already normalised so the team in possession attacks towards +x (pitch 105 x 68).

Run from the repository root:  python 10-tactics-claims/claims.py  ->  10-tactics-claims/outputs/results.json
"""
from pathlib import Path
import glob
import json

import numpy as np
import pandas as pd

DATA = Path("data/skillcorner")
OUT = Path(__file__).parent / "outputs"
FPS = 10
B = 2000
RNG = np.random.default_rng(0)
OPEN_REGAIN = {"recovery", "pass_interception"}
RESTART = {"throw_in_reception", "goal_kick_reception", "free_kick_reception", "corner_reception"}


def load_events():
    fs = sorted(glob.glob(str(DATA / "*" / "*_dynamic_events.csv")))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)


def team_possessions(ev):
    pp = ev[ev.event_type == "player_possession"].sort_values(["match_id", "period", "frame_start"]).copy()
    pp["tp"] = pp.first_player_possession_in_team_possession.astype(int).cumsum()
    first = pp.drop_duplicates("tp", keep="first").set_index("tp")
    last = pp.drop_duplicates("tp", keep="last").set_index("tp")
    shots = pp[pp.end_type == "shot"].drop_duplicates("tp").set_index("tp")
    tp = pd.DataFrame({
        "match_id": first.match_id, "period": first.period, "team_id": first.team_id, "team": first.team_shortname,
        "start": first.frame_start, "end": last.frame_end,
        "start_type": first.start_type, "interrupted": first.game_interruption_before.notna(),
        "x_start": first.x_start, "y_start": first.y_start,
        "end_type": last.end_type, "x_end": last.x_end,
        "ahead_end": last.n_teammates_ahead_end, "last_event": last.event_id, "last_player": last.player_id,
    })
    tp["shot_frame"] = shots.frame_end.reindex(tp.index)
    tp["shot"] = tp.shot_frame.notna()
    tp["goal"] = pp.groupby("tp").apply(lambda g: bool(((g.end_type == "shot") & g.lead_to_goal).any()), include_groups=False)
    tp["dur"] = (tp.end - tp.start) / FPS
    tp["t_shot"] = (tp.shot_frame - tp.start) / FPS
    same = lambda s: s.shift(-1).eq(tp.match_id) & tp.period.shift(-1).eq(tp.period)
    nxt = same(tp.match_id)
    for c in ["team_id", "start", "start_type", "interrupted", "shot", "t_shot", "x_start"]:
        tp["next_" + c] = tp[c].shift(-1).where(nxt)
    prv = tp.match_id.shift(1).eq(tp.match_id) & tp.period.shift(1).eq(tp.period)
    for c in ["team_id", "end", "start", "start_type", "interrupted"]:
        tp["prev_" + c] = tp[c].shift(1).where(prv)
    tp["open_regain"] = tp.start_type.isin(OPEN_REGAIN) & ~tp.interrupted & tp.prev_team_id.ne(tp.team_id) & prv
    tp["restart"] = tp.start_type.isin(RESTART)
    return tp, pp


def cluster_boot(df, stat, cluster="team_id", b=B):
    """Percentile 90% interval of stat(df) resampling whole teams."""
    df = df.reset_index(drop=True)
    idx = list(df.groupby(cluster).indices.values())
    out = []
    for _ in range(b):
        pick = RNG.integers(0, len(idx), len(idx))
        out.append(stat(df.iloc[np.concatenate([idx[k] for k in pick])]))
    out = np.array(out, dtype=float)
    out = out[np.isfinite(out)]
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def est(df, stat, cluster="team_id", b=300):
    """Slow general path (refits a model per resample): used only for the regression coefficients."""
    if len(df) == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    lo, hi = cluster_boot(df, stat, cluster, b)
    return {"value": float(stat(df)), "lo": lo, "hi": hi, "n": int(len(df))}


# Fast path: a team resample is a vector of team multiplicities, so every ratio of sums is a matrix product.
def team_weights(df):
    codes = pd.factorize(df.team_id)[0]
    T = codes.max() + 1
    M = np.stack([np.bincount(RNG.integers(0, T, T), minlength=T) for _ in range(B)])
    return M[:, codes].astype(float)


def pack(value, boots, n):
    boots = boots[np.isfinite(boots)]
    if not np.isfinite(value) or len(boots) == 0:
        return {"value": None, "lo": None, "hi": None, "n": int(n)}
    return {"value": float(value), "lo": float(np.percentile(boots, 5)), "hi": float(np.percentile(boots, 95)), "n": int(n)}


def ratio(df, num, den=None, scale=1.0):
    if len(df) == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    num = np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    W = team_weights(df)[:, ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = scale * (W @ num[ok]) / (W @ den[ok])
        value = scale * num[ok].sum() / den[ok].sum()
    return pack(value, boots, ok.sum())


def mean(df, y):
    return ratio(df, y)


def diff(df, y, m1, m2):
    """mean(y | m1) - mean(y | m2), teams resampled jointly."""
    if len(df) == 0:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    y = np.asarray(y, float); m1 = np.asarray(m1, bool); m2 = np.asarray(m2, bool)
    W = team_weights(df)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (W[:, m1] @ y[m1]) / W[:, m1].sum(1) - (W[:, m2] @ y[m2]) / W[:, m2].sum(1)
        value = y[m1].mean() - y[m2].mean()
    return pack(value, boots, len(df))


# ---------------------------------------------------------------- 09: the transition window
BINS = [0, 5, 10, 15, 20, 30, 60]


def hazard(df, a, b):
    """Shots per minute of possession while the possession is still alive between a and b seconds after it started."""
    stop = df.t_shot.where(df.shot, df.dur)            # time at risk ends at the first shot or when the ball is lost
    t = (np.minimum(stop, b) - a).clip(lower=0)
    events = (df.shot & (df.t_shot >= a) & (df.t_shot < b)).astype(float)
    return ratio(df, events, t, scale=60)


def transition(tp):
    reg = tp[tp.open_regain].copy()
    rst = tp[tp.restart].copy()
    res = {"n_regains": int(len(reg)), "n_restarts": int(len(rst)), "hazard": []}
    for a, b in zip(BINS[:-1], BINS[1:]):
        row = {"from": a, "to": b}
        for name, df in (("regain", reg), ("restart", rst)):
            e = hazard(df, a, b)
            row[name] = e
            row[name + "_alive"] = int((df.dur > a).sum())
        res["hazard"].append(row)
    # share of all shots after regains that come in the first 5 / 10 s, and P(shot) per possession
    res["p_shot_regain"] = mean(reg, reg.shot)
    res["p_shot_restart"] = mean(rst, rst.shot)
    res["share_regain_shots_first5"] = mean(reg[reg.shot], reg[reg.shot].t_shot < 5)
    res["share_regain_shots_first10"] = mean(reg[reg.shot], reg[reg.shot].t_shot < 10)
    # where the regain happens matters: regains in the opponent half shoot more. Report by third.
    reg["third"] = pd.cut(reg.x_start, [-60, -17.5, 17.5, 60], labels=["defensive", "middle", "attacking"])
    res["p_shot_regain_by_third"] = {str(k): mean(g, g.shot) for k, g in reg.groupby("third", observed=True)}

    # counter-press: the team regains within 5 s of having lost it in open play
    lost = tp.prev_team_id.ne(tp.team_id)
    # the possession two steps back belongs to the same team: it lost the ball, the opponent had it briefly, team won it back
    tp2_team = tp.team_id.shift(2).where(tp.match_id.shift(2).eq(tp.match_id) & tp.period.shift(2).eq(tp.period))
    tp2_end = tp.end.shift(2)
    tp["since_loss"] = (tp.start - tp2_end) / FPS
    cp_mask = tp.open_regain & lost & tp2_team.eq(tp.team_id) & tp.prev_interrupted.eq(False)
    reg2 = tp[cp_mask].copy()
    reg2["counterpress"] = reg2.since_loss <= 5
    res["counterpress"] = {
        "n": int(len(reg2)), "n_within5": int(reg2.counterpress.sum()),
        "p_shot_within5": mean(reg2[reg2.counterpress], reg2[reg2.counterpress].shot),
        "p_shot_later": mean(reg2[~reg2.counterpress], reg2[~reg2.counterpress].shot),
        "x_start_within5": float(reg2[reg2.counterpress].x_start.median()),
        "x_start_later": float(reg2[~reg2.counterpress].x_start.median()),
        "diff": diff(reg2, reg2.shot, reg2.counterpress, ~reg2.counterpress),
    }
    # same comparison inside the opponent half only, to take location out
    oh = reg2[reg2.x_start > 0]
    res["counterpress"]["diff_opp_half"] = diff(oh, oh.shot, oh.counterpress, ~oh.counterpress)
    res["counterpress"]["n_opp_half"] = [int(oh.counterpress.sum()), int((~oh.counterpress).sum())]
    return res


# ---------------------------------------------------------------- 05: rest defence
def rest_defence(tp):
    """Losses in open play: the opponent wins it back without a stoppage. Rest = outfield teammates goal-side of the ball."""
    lo = tp[tp.next_team_id.ne(tp.team_id) & tp.next_start_type.isin(OPEN_REGAIN)
            & tp.next_interrupted.eq(False) & tp.end_type.isin(["pass", "possession_loss"]) & tp.x_end.notna()].copy()
    # n_teammates_ahead_end counts the 10 teammates (goalkeeper included) ahead of the ball carrier at the end of his
    # possession. Behind or level = 10 - ahead; minus the goalkeeper = outfield players behind the ball.
    lo["rest"] = (9 - lo.ahead_end).clip(lower=0)        # -1 when the goalkeeper himself lost it
    lo["counter_shot"] = lo.next_shot.astype(bool)
    lo["counter_shot15"] = lo.counter_shot & (lo.next_t_shot <= 15)
    lo["zone"] = pd.cut(lo.x_end, [-60, 0, 17.5, 60], labels=["own half", "middle-attacking", "final third"])
    res = {"n": int(len(lo)), "rest_dist": lo.rest.value_counts().sort_index().to_dict()}
    res["by_rest"] = []
    lo["rest_band"] = pd.cut(lo.rest, [-1, 3, 4, 5, 6, 10], labels=["0-3", "4", "5", "6", "7+"])
    for k, g in lo.groupby("rest_band", observed=True):
        res["by_rest"].append({"band": str(k), **mean(g, g.counter_shot),
                               "x_end_median": float(g.x_end.median())})
    # the guide's rule: at least 5 players (3+2) behind the ball. Compare inside the opponent half, where it matters.
    oh = lo[lo.x_end > 0]
    res["opp_half"] = {
        "n": int(len(oh)), "n_5plus": int((oh.rest >= 5).sum()),
        "p_5plus": mean(oh[oh.rest >= 5], oh[oh.rest >= 5].counter_shot),
        "p_under5": mean(oh[oh.rest < 5], oh[oh.rest < 5].counter_shot),
        "diff": diff(oh, oh.counter_shot, oh.rest < 5, oh.rest >= 5),
        "diff15": diff(oh, oh.counter_shot15, oh.rest < 5, oh.rest >= 5),
    }
    # logistic regression: counter shot ~ rest + ball x, team-clustered bootstrap on the rest coefficient
    from sklearn.linear_model import LogisticRegression

    def coef(d):
        if d.counter_shot.nunique() < 2:
            return np.nan
        X = np.c_[d.rest, d.x_end]
        m = LogisticRegression(alpha=1e-6, max_iter=1000).fit(X, d.counter_shot)
        return m.coef_[0][0]
    res["logit_rest_per_player"] = est(lo, coef)
    res["odds_ratio_per_player"] = {k: float(np.exp(v)) for k, v in res["logit_rest_per_player"].items() if k != "n" and v is not None}
    return res, lo


# ---------------------------------------------------------------- 05: check the event count against tracking
def tracking_check(lo):
    rows = []
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()):
        mid = int(folder.name)
        trk = folder / f"{mid}_tracking_extrapolated.jsonl"
        if not trk.exists():
            continue
        meta = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        gk = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
        home = meta["home_team"]["id"]
        L = lo[lo.match_id == mid]
        need = {int(r.end): r for r in L.itertuples()}
        with open(trk, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i not in need:
                    continue
                fr = json.loads(line)
                r = need[i]
                bx = fr["ball_data"]["x"]
                if bx is None or not fr["player_data"]:
                    continue
                side = meta["home_team_side"][int(r.period) - 1]
                s = 1 if (side == "left_to_right") == (r.team_id == home) else -1
                mates = [q for q in fr["player_data"] if team_of.get(q["player_id"]) == r.team_id and q["player_id"] not in gk]
                behind = sum(s * q["x"] < s * bx for q in mates)
                rows.append({"match_id": mid, "event_rest": r.rest, "tracking_rest": behind,
                             "detected": np.mean([q["is_detected"] for q in mates]) if mates else np.nan})
    t = pd.DataFrame(rows)
    if t.empty:
        return {}
    from scipy.stats import spearmanr
    return {"n": int(len(t)), "spearman": float(spearmanr(t.event_rest, t.tracking_rest)[0]),
            "mean_abs_diff": float((t.event_rest - t.tracking_rest).abs().mean()),
            "exact": float((t.event_rest == t.tracking_rest).mean()),
            "within1": float(((t.event_rest - t.tracking_rest).abs() <= 1).mean()),
            "same_side_of_5": float(((t.event_rest >= 5) == (t.tracking_rest >= 5)).mean()),
            "detected_share": float(t.detected.mean())}


# ---------------------------------------------------------------- 01: half-spaces
CH = {"wide_left": "wide", "wide_right": "wide", "half_space_left": "half-space", "half_space_right": "half-space",
      "center": "centre"}


def half_spaces(pp, tp):
    """Receptions: player possessions that start with a pass reception, in the middle and attacking thirds."""
    pp = pp.copy()
    shot_frame = tp.shot_frame
    pp["tp_shot_frame"] = pp.tp.map(shot_frame)
    r = pp[pp.start_type == "pass_reception"].copy()
    r["channel"] = r.channel_start.map(CH)
    r["shot_after"] = r.tp_shot_frame.notna() & (r.tp_shot_frame >= r.frame_start)
    r["shot10"] = r.shot_after & ((r.tp_shot_frame - r.frame_start) / FPS <= 10)
    xt = pd.read_csv(DATA / "xt_possessions.csv")[["match_id", "event_id", "xt", "possession_epv_total"]]
    r = r.merge(xt, on=["match_id", "event_id"], how="left")   # event ids repeat across matches
    res = {}
    for third in ["middle_third", "attacking_third"]:
        g = r[r.third_start == third]
        res[third] = {}
        for ch in ["wide", "half-space", "centre"]:
            h = g[g.channel == ch]
            res[third][ch] = {"shot10": mean(h, h.shot10),
                              "xt": mean(h, h.xt),
                              "share": float(len(h) / len(g))}
        res[third]["hs_minus_wide"] = diff(g, g.shot10, g.channel == "half-space", g.channel == "wide")
        res[third]["hs_minus_centre"] = diff(g, g.shot10, g.channel == "half-space", g.channel == "centre")
    # access: completion of passes aimed at a teammate in each channel. The reception channel exists only for completed
    # passes, so use where the target stood at the moment of the pass.
    p = pp[(pp.end_type == "pass") & pp.player_targeted_channel_pass.notna() & pp.pass_outcome.notna()].copy()
    p["target_channel"] = p.player_targeted_channel_pass.map(CH)
    p["ok"] = p.pass_outcome.eq("successful")
    res["completion"] = {}
    for third in ["middle_third", "attacking_third"]:
        g = p[p.player_targeted_third_pass == third]
        res["completion"][third] = {ch: mean(g[g.target_channel == ch], g[g.target_channel == ch].ok)
                                    for ch in ["wide", "half-space", "centre"]}
    # access and danger together: every pass aimed at a teammate in the channel, completed or not -> shot within 10 s
    p["shot10"] = p.tp_shot_frame.notna() & (p.tp_shot_frame >= p.frame_end) & ((p.tp_shot_frame - p.frame_end) / FPS <= 10)
    res["per_attempt"] = {}
    for third in ["middle_third", "attacking_third"]:
        g = p[p.player_targeted_third_pass == third]
        res["per_attempt"][third] = {ch: mean(g[g.target_channel == ch], g[g.target_channel == ch].shot10)
                                     for ch in ["wide", "half-space", "centre"]}
        res["per_attempt"][third]["hs_minus_wide"] = diff(g, g.shot10, g.target_channel == "half-space", g.target_channel == "wide")
        res["per_attempt"][third]["hs_minus_centre"] = diff(g, g.shot10, g.target_channel == "half-space", g.target_channel == "centre")
    # same reception, same distance: logistic regression with ball x and y-distance to the centre line
    from sklearn.linear_model import LogisticRegression
    g = r[r.third_start.isin(["middle_third", "attacking_third"])].copy()

    def coefs(d):
        X = np.c_[d.x_start, d.channel.eq("half-space"), d.channel.eq("centre")]
        if d.shot10.nunique() < 2:
            return np.nan
        return LogisticRegression(alpha=1e-6, max_iter=1000).fit(X, d.shot10).coef_[0][1]
    res["logit_halfspace_vs_wide_given_x"] = est(g, coefs)
    res["odds_ratio_halfspace_vs_wide_given_x"] = {k: float(np.exp(v)) for k, v in
                                                   res["logit_halfspace_vs_wide_given_x"].items() if k != "n" and v is not None}
    return res


def main():
    ev = load_events()
    tp, pp = team_possessions(ev)
    out = {"n_matches": int(tp.match_id.nunique()), "n_team_possessions": int(len(tp)),
           "n_teams": int(tp.team_id.nunique()), "p_shot_all": float(tp.shot.mean())}
    out["transition"] = transition(tp)
    out["rest_defence"], lo = rest_defence(tp)
    out["rest_defence"]["tracking_check"] = tracking_check(lo)
    out["half_spaces"] = half_spaces(pp, tp)
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
