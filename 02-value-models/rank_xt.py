"""Fit xT on the five training tournaments, then rank Euro 2024 players by xT added per 90 minutes.

Run from the repository root (after build_actions.py):  python 02-value-models/rank_xt.py
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

sys.path.insert(0, str(Path(__file__).parent))
import xt  # noqa: E402

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
MIN_MINUTES = 270  # three full matches
PASS_C, CARRY_C = "#1D3C6E", "#7FA7D9"


def player_table(players: pd.DataFrame, game_ids) -> pd.DataFrame:
    p = players[players.game_id.isin(game_ids)].copy()
    p["name"] = p["nickname"].fillna(p["player_name"])
    return p.groupby("player_id").agg(name=("name", "first"), team_id=("team_id", "first"),
                                      minutes=("minutes_played", "sum"), games=("game_id", "nunique"))


def main():
    actions = pd.read_parquet("data/actions.parquet")
    games = pd.read_parquet("data/games.parquet")
    players = pd.read_parquet("data/players.parquet")
    train_ids = games[games.split == "train"].game_id
    test_ids = games[games.split == "test"].game_id

    grid, info = xt.fit(actions[actions.game_id.isin(train_ids)])
    np.save(OUT / "xt_grid.npy", grid)
    print("xT fitted:", info)

    test = actions[actions.game_id.isin(test_ids)].copy()
    test["xt"] = xt.rate(test, grid)
    rated = test.dropna(subset=["xt"])
    rated.to_parquet("data/euro2024_xt_actions.parquet", index=False)
    by = rated.assign(kind=np.where(rated.type_name == "dribble", "carry", "pass")) \
        .pivot_table(index="player_id", columns="kind", values="xt", aggfunc="sum", fill_value=0)
    table = player_table(players, test_ids).join(by, how="inner")
    table["xt"] = table["pass"] + table["carry"]
    table = table[table.minutes >= MIN_MINUTES].copy()
    for c in ("pass", "carry", "xt"):
        table[f"{c}_p90"] = table[c] / table.minutes * 90
    table = table.sort_values("xt_p90", ascending=False)
    table.to_csv(OUT / "euro2024_xt_ranking.csv", float_format="%.4f")
    print(f"\n{len(table)} players with {MIN_MINUTES}+ minutes. Top 15 by xT per 90:")
    print(table.head(15)[["name", "minutes", "pass_p90", "carry_p90", "xt_p90"]].round(3).to_string())
    (OUT / "xt_info.json").write_text(json.dumps({**info, "players_ranked": len(table)}, indent=2))

    # 1. the grid itself
    pitch = Pitch(pitch_type="custom", pitch_length=xt.L, pitch_width=xt.W, line_color="#444", linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(10, 6.8))
    xs = (np.arange(xt.COLS) + .5) * xt.L / xt.COLS
    ys = (np.arange(xt.ROWS) + .5) * xt.W / xt.ROWS
    gx, gy = np.meshgrid(xs, ys)
    stats = pitch.bin_statistic(gx.ravel(), gy.ravel(), grid.ravel(), statistic="mean", bins=(xt.COLS, xt.ROWS))
    pitch.heatmap(stats, ax=ax, cmap="Blues", edgecolors="#f4f4f4", vmin=0, vmax=0.25)
    pitch.label_heatmap(stats, ax=ax, str_format="{:.2f}", fontsize=7, color="#222", ha="center", va="center",
                        exclude_zeros=True)
    ax.set_title("Expected Threat (xT), 16 × 12 zones, attacking left to right", fontsize=13)
    fig.text(0.5, 0.03, f"Fitted on {info['moves']:,} open-play moves and {info['shots']:,} shots "
             "(WC 2018/22, Euro 2020, Copa 2024, AFCON 2023) · Data: Hudl StatsBomb open data",
             ha="center", fontsize=8, color="#555")
    fig.savefig(OUT / "xt_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. top 15 players, split by passes and carries
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    ax.barh(top.name, top.pass_p90, color=PASS_C, label="Passes and crosses")
    ax.barh(top.name, top.carry_p90, left=top.pass_p90, color=CARRY_C, label="Carries")
    for i, v in enumerate(top.xt_p90):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("xT added per 90 minutes (successful open-play moves)")
    ax.set_title(f"Euro 2024: who moved the ball into danger? (min. {MIN_MINUTES} minutes)", fontsize=12, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "xT grid fitted on five other tournaments · Data: Hudl StatsBomb open data", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "euro2024_xt_top15.png", dpi=200)
    plt.close(fig)
    print(f"\nsaved figures and ranking to {OUT}")


if __name__ == "__main__":
    main()
