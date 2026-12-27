"""How stable is the VAEP player ranking? Retrain on bootstrap resamples of the training matches and compare.

Each run samples the 263 training matches with replacement, refits both probability models,
values every Euro 2024 action and ranks players by VAEP per 90. The same is done for xT, refitting the grid.
Run from the repository root (after build_actions.py):  python 02-value-models/vaep_stability.py
"""
from pathlib import Path
import importlib.util
import json
import sys
import warnings

import numpy as np
import pandas as pd
import socceraction.vaep.formula as vaepformula
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import xt  # noqa: E402

spec = importlib.util.spec_from_file_location("vaep_model", HERE / "vaep_model.py")
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)
OUT = HERE / "outputs"
RUNS = 5
LEARNER = sys.argv[1] if len(sys.argv) > 1 else vm.LEARNER


def main():
    actions = pd.read_parquet("data/actions.parquet")
    games = pd.read_parquet("data/games.parquet")
    players = pd.read_parquet("data/players.parquet")
    per_game = {g.game_id: vm.game_matrices(actions[actions.game_id == g.game_id], g.home_team_id)
                for g in games.itertuples()}
    train_ids = games[games.split == "train"].game_id.to_numpy()
    test_ids = games[games.split == "test"].game_id.tolist()
    Xte = pd.concat([per_game[i][1] for i in test_ids], ignore_index=True)
    test_actions = pd.concat([per_game[i][0] for i in test_ids], ignore_index=True)
    lengths = [len(per_game[i][0]) for i in test_ids]
    mins = players[players.game_id.isin(test_ids)].groupby("player_id").minutes_played.sum()
    keep = mins[mins >= vm.MIN_MINUTES].index
    test_xt_actions = actions[actions.game_id.isin(test_ids)]

    vaep_runs, xt_runs = {}, {}
    rng = np.random.default_rng(42)
    for run in range(RUNS):
        sample = rng.choice(train_ids, size=len(train_ids), replace=True)
        Xtr = pd.concat([per_game[i][1] for i in sample], ignore_index=True)
        Ytr = pd.concat([per_game[i][2] for i in sample], ignore_index=True)
        p = {}
        for col in ("scores", "concedes"):
            clf = HistGradientBoostingClassifier(**vm.PARAMS[LEARNER], random_state=run)
            p[col] = clf.fit(Xtr, Ytr[col]).predict_proba(Xte)[:, 1]
        vals, start = [], 0
        for i, n in zip(test_ids, lengths):
            vals.append(vaepformula.value(per_game[i][0], pd.Series(p["scores"][start:start + n]),
                                          pd.Series(p["concedes"][start:start + n])))
            start += n
        v = pd.concat(vals, ignore_index=True)["vaep_value"]
        vaep_runs[run] = (v.groupby(test_actions.player_id).sum().reindex(keep) / mins.reindex(keep) * 90)

        sample_actions = pd.concat([actions[actions.game_id == i] for i in sample], ignore_index=True)
        grid, _ = xt.fit(sample_actions)
        r = xt.rate(test_xt_actions, grid)
        xt_runs[run] = (r.groupby(test_xt_actions.player_id).sum().reindex(keep) / mins.reindex(keep) * 90)
        print(f"run {run + 1}/{RUNS} done", flush=True)

    def pairwise(runs):
        df = pd.DataFrame(runs).fillna(0)
        rhos = [spearmanr(df[a], df[b]).statistic for a in df for b in df if a < b]
        return df, float(np.mean(rhos)), float(np.min(rhos))

    vdf, v_mean, v_min = pairwise(vaep_runs)
    xdf, x_mean, x_min = pairwise(xt_runs)
    ranks = vdf.rank(ascending=False)
    names = players.assign(name=players.nickname.fillna(players.player_name)).groupby("player_id").name.first()
    top = vdf.mean(axis=1).sort_values(ascending=False).head(15).index
    spread = pd.DataFrame({"name": names.reindex(top), "vaep_p90_mean": vdf.loc[top].mean(axis=1),
                           "best_rank": ranks.loc[top].min(axis=1).astype(int),
                           "worst_rank": ranks.loc[top].max(axis=1).astype(int)})
    print(f"\nPlayers: {len(keep)}. Mean pairwise Spearman between runs: VAEP {v_mean:.2f} (min {v_min:.2f}), "
          f"xT {x_mean:.2f} (min {x_min:.2f})")
    print(spread.round(3).to_string())
    spread.to_csv(OUT / f"vaep_stability_top15_{LEARNER}.csv", float_format="%.4f")
    (OUT / f"stability_{LEARNER}.json").write_text(json.dumps({"learner": LEARNER, "params": vm.PARAMS[LEARNER],
                                                    "runs": RUNS, "players": len(keep),
                                                    "vaep_spearman_mean": v_mean, "vaep_spearman_min": v_min,
                                                    "xt_spearman_mean": x_mean, "xt_spearman_min": x_min}, indent=2))


if __name__ == "__main__":
    main()
