"""VAEP (Decroos et al., KDD 2019) with socceraction features and a scikit-learn gradient-boosting learner.

VAEP value of an action = change in P(team scores within the next 10 actions) minus change in P(concedes).
Train the two probability models on the five training tournaments, value every Euro 2024 action,
then compare the per-90 player ranking with xT.
Run from the repository root (after build_actions.py and rank_xt.py):  python 02-value-models/vaep_model.py
"""
from pathlib import Path
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import socceraction.spadl as spadl
import socceraction.vaep.features as fs
import socceraction.vaep.formula as vaepformula
import socceraction.vaep.labels as lab
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "outputs"
MIN_MINUTES = 270
# Learner settings. "default" overfits the rare labels (see vaep_stability.py); "regularized" is used for results.
PARAMS = {
    "default": dict(max_iter=300, learning_rate=0.1),
    "regularized": dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=500,
                        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30),
}
LEARNER = "regularized"
# The standard VAEP feature set without actiontype_result_onehot (414 of 568 columns, mostly empty).
XFNS = [fs.actiontype_onehot, fs.result_onehot, fs.bodypart_onehot, fs.time, fs.startlocation, fs.endlocation,
        fs.startpolar, fs.endpolar, fs.movement, fs.team, fs.time_delta, fs.space_delta, fs.goalscore]


def game_matrices(actions, home_team_id):
    """Stored actions are per-team left to right; flip back (the flip is its own inverse) to SPADL's orientation.
    Penalty shoot-outs (period 5) are not open play and break the scores/concedes sequence, so they are dropped."""
    actions = actions[actions.period_id < 5]
    orig = spadl.play_left_to_right(actions.reset_index(drop=True), home_team_id)
    gs = fs.play_left_to_right(fs.gamestates(orig, 3), home_team_id)
    X = pd.concat([fn(gs) for fn in XFNS], axis=1).astype("float32")
    Y = pd.concat([lab.scores(orig), lab.concedes(orig)], axis=1)
    return orig, X, Y


def main():
    actions = pd.read_parquet("data/actions.parquet")
    games = pd.read_parquet("data/games.parquet")
    players = pd.read_parquet("data/players.parquet")

    per_game = {}
    for g in games.itertuples():
        per_game[g.game_id] = game_matrices(actions[actions.game_id == g.game_id], g.home_team_id)
    train_ids = games[games.split == "train"].game_id.tolist()
    test_ids = games[games.split == "test"].game_id.tolist()
    Xtr = pd.concat([per_game[i][1] for i in train_ids], ignore_index=True)
    Ytr = pd.concat([per_game[i][2] for i in train_ids], ignore_index=True)
    Xte = pd.concat([per_game[i][1] for i in test_ids], ignore_index=True)
    Yte = pd.concat([per_game[i][2] for i in test_ids], ignore_index=True)
    print(f"train {Xtr.shape}, test {Xte.shape}")

    probs, metrics = {}, {}
    for col in ("scores", "concedes"):
        clf = HistGradientBoostingClassifier(**PARAMS[LEARNER], random_state=0)
        clf.fit(Xtr, Ytr[col])
        probs[col] = clf.predict_proba(Xte)[:, 1]
        metrics[col] = {"auc": roc_auc_score(Yte[col], probs[col]), "brier": brier_score_loss(Yte[col], probs[col]),
                        "base_rate": float(Yte[col].mean())}
    print("test metrics:", json.dumps(metrics, indent=1))

    test_actions = pd.concat([per_game[i][0] for i in test_ids], ignore_index=True)
    values = []
    start = 0
    for i in test_ids:  # the formula looks at the previous action, so apply it game by game
        n = len(per_game[i][0])
        values.append(vaepformula.value(per_game[i][0], pd.Series(probs["scores"][start:start + n]),
                                        pd.Series(probs["concedes"][start:start + n])))
        start += n
    test_actions = pd.concat([test_actions, pd.concat(values, ignore_index=True)], axis=1)
    test_actions.to_parquet("data/euro2024_vaep_actions.parquet", index=False)

    p = players[players.game_id.isin(test_ids)].copy()
    p["name"] = p["nickname"].fillna(p["player_name"])
    mins = p.groupby("player_id").agg(name=("name", "first"), minutes=("minutes_played", "sum"))
    v = test_actions.groupby("player_id")[["offensive_value", "defensive_value", "vaep_value"]].sum()
    shots = test_actions.type_name.str.startswith("shot")
    v["goals"] = test_actions[shots & test_actions.result_name.eq("success")].groupby("player_id").size()
    # The same action types xT rates (passes, crosses, carries), failed ones included: an apples-to-apples view.
    moves = test_actions.type_name.isin(["pass", "cross", "dribble"])
    v["moves_value"] = test_actions[moves].groupby("player_id").vaep_value.sum()
    v[["goals", "moves_value"]] = v[["goals", "moves_value"]].fillna(0)
    table = mins.join(v, how="inner")
    table = table[table.minutes >= MIN_MINUTES].copy()
    for c in ("offensive_value", "defensive_value", "vaep_value", "moves_value"):
        table[c.replace("_value", "_p90")] = table[c] / table.minutes * 90

    xt = pd.read_csv(OUT / "euro2024_xt_ranking.csv", index_col="player_id")[["xt_p90"]]
    both = table.join(xt, how="inner").sort_values("vaep_p90", ascending=False)
    both.to_csv(OUT / "euro2024_vaep_vs_xt.csv", float_format="%.4f")
    rho = spearmanr(both.vaep_p90, both.xt_p90).statistic
    rho_off = spearmanr(both.offensive_p90, both.xt_p90).statistic
    rho_moves = spearmanr(both.moves_p90, both.xt_p90).statistic
    both["rank_vaep"] = both.vaep_p90.rank(ascending=False).astype(int)
    both["rank_xt"] = both.xt_p90.rank(ascending=False).astype(int)
    print(f"\n{len(both)} players. Spearman xT vs VAEP: {rho:.2f} · vs offensive VAEP: {rho_off:.2f} "
          f"· vs VAEP of passes, crosses and carries only: {rho_moves:.2f}")
    print("Top 15 by VAEP per 90:")
    print(both.head(15)[["name", "minutes", "goals", "offensive_p90", "defensive_p90", "vaep_p90", "moves_p90",
                         "xt_p90", "rank_xt"]].round(3).to_string())
    print("\nTop 10 by VAEP of passes, crosses and carries per 90:")
    print(both.nlargest(10, "moves_p90")[["name", "minutes", "moves_p90", "xt_p90", "rank_xt"]].round(3).to_string())
    (OUT / "vaep_metrics.json").write_text(json.dumps({**metrics, "players": len(both), "spearman_xt_vaep": rho,
                                                       "spearman_xt_offensive_vaep": rho_off,
                                                       "spearman_xt_vaep_moves": rho_moves}, indent=2))

    # scatter: total VAEP (left) and VAEP of the same moves xT rates (right)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True)
    for ax, col, ylab, r_ in ((axes[0], "vaep_p90", "VAEP per 90, every on-ball action", rho),
                              (axes[1], "moves_p90", "VAEP per 90, passes, crosses, carries only", rho_moves)):
        ax.scatter(both.xt_p90, both[col], s=16, color="#9FB6D6", edgecolors="none")
        label = pd.concat([both.nlargest(6, col), both.nlargest(6, "xt_p90")]).drop_duplicates()
        ax.scatter(label.xt_p90, label[col], s=24, color="#1D3C6E")
        for _, r in label.iterrows():
            ax.annotate(r["name"], (r.xt_p90, r[col]), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
        ax.set_xlabel("xT added per 90 (successful passes, crosses, carries)")
        ax.set_ylabel(ylab)
        ax.set_title(f"Spearman ρ = {r_:.2f}", fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Euro 2024, {len(both)} players: goals drive total VAEP; on the same moves, VAEP and xT agree more",
                 fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"Min. {MIN_MINUTES} minutes · both models fitted on five other tournaments · Data: Hudl StatsBomb open data",
             fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "xt_vs_vaep.png", dpi=200)
    plt.close(fig)
    print(f"\nsaved {OUT / 'xt_vs_vaep.png'} and {OUT / 'euro2024_vaep_vs_xt.csv'}")


if __name__ == "__main__":
    main()
