"""Train two logistic-regression xG models and compare them with StatsBomb xG on a held-out tournament.

Train: WC 2018, WC 2022, Euro 2020, Copa America 2024, AFCON 2023. Test: Euro 2024.
Run from the repository root (after build_dataset.py):  python 01-xg-model/train_xg.py
"""
from pathlib import Path
import json
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import features as F  # noqa: E402

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
BLUE, RED, GREY = "#1D3C6E", "#C8102E", "#9a9a9a"


def fit(train, cols):
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=0.01, max_iter=2000))
    model.fit(train[cols], train["goal"])
    return model


def scores(y, p):
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p),
            "xg_sum": float(np.sum(p)), "goals": int(np.sum(y))}


def main():
    df = F.build(pd.read_parquet("data/shots.parquet"))
    train, test = df[df.split == "train"].copy(), df[df.split == "test"].copy()
    medians = train[F.FULL].median()
    train[F.FULL], test[F.FULL] = train[F.FULL].fillna(medians), test[F.FULL].fillna(medians)

    base, full = fit(train, F.BASE), fit(train, F.FULL)
    test["xg_base"] = base.predict_proba(test[F.BASE])[:, 1]
    test["xg_full"] = full.predict_proba(test[F.FULL])[:, 1]
    rate = train["goal"].mean()

    results = {
        "Constant (training goal rate)": scores(test.goal, np.full(len(test), rate)),
        "Model A: distance + angle": scores(test.goal, test.xg_base),
        "Model B: + header, free kick, first time, pressure, defenders in cone, keeper position": scores(test.goal, test.xg_full),
        "StatsBomb xG": scores(test.goal, test.shot_statsbomb_xg),
    }
    table = pd.DataFrame(results).T
    print(f"Test: Euro 2024, {len(test)} non-penalty shots, {int(test.goal.sum())} goals")
    print(table.round(4).to_string())
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))

    coef = pd.Series(full[-1].coef_[0], index=F.FULL).sort_values()
    print("\nModel B coefficients (per standard deviation):\n", coef.round(3).to_string())
    joblib.dump({"model": full, "cols": F.FULL, "medians": medians}, OUT / "xg_model.joblib")

    # 1. calibration on the test tournament
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 0.35], [0, 0.35], color=GREY, lw=1, ls="--", label="Perfect calibration")
    for col, label, c in (("xg_full", "Model B (mine)", BLUE), ("shot_statsbomb_xg", "StatsBomb xG", RED)):
        frac, mean = calibration_curve(test.goal, test[col], n_bins=8, strategy="quantile")
        ax.plot(mean, frac, "o-", color=c, label=label, lw=1.8, ms=5)
    ax.set_xlabel("Predicted xG (bin mean)")
    ax.set_ylabel("Observed goal rate")
    ax.set_title("Calibration on Euro 2024 (held out)", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005, "Data: Hudl StatsBomb open data", fontsize=7, color="#666")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=200)
    plt.close(fig)

    # 2. per-shot agreement with StatsBomb
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(test.shot_statsbomb_xg, test.xg_full, s=10, alpha=0.35, color=BLUE, edgecolors="none")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    r = np.corrcoef(test.shot_statsbomb_xg, test.xg_full)[0, 1]
    ax.set_xlabel("StatsBomb xG")
    ax.set_ylabel("Model B xG")
    ax.set_title(f"Shot by shot, Euro 2024 (r = {r:.2f})", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "model_vs_statsbomb.png", dpi=200)
    plt.close(fig)

    # 3. what the model learned: xG of a right-foot open-play shot, one defender in the cone, keeper on his line
    xs, ys = np.meshgrid(np.arange(60.5, 120, 1.0), np.arange(0.5, 80, 1.0))
    grid = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()})
    dx, dy = F.GOAL_X - grid.x, 40 - grid.y
    grid["distance"] = np.hypot(dx, dy)
    grid["angle"] = np.arctan2(8 * dx, dx ** 2 + dy ** 2 - 16) % np.pi
    for c, v in {"is_header": 0, "is_free_kick": 0, "first_time": 0, "under_pressure": 0,
                 "defenders_in_cone": 1, "gk_off_line": 1.5}.items():
        grid[c] = v
    grid["xg"] = full.predict_proba(grid[F.FULL])[:, 1]
    pitch = VerticalPitch(half=True, line_color="#666", linewidth=1, pad_bottom=-4)
    fig, ax = pitch.draw(figsize=(6.2, 5.2))
    stats = pitch.bin_statistic(grid.x, grid.y, grid.xg, statistic="mean", bins=(120, 80))
    hm = pitch.heatmap(stats, ax=ax, cmap="Blues", vmin=0, vmax=0.5, zorder=0.5)
    # Label a few reference spots; pitch.text handles the vertical flip.
    for x, y in ((114, 40), (108, 40), (102, 40), (102, 22), (96, 40)):
        dx_, dy_ = F.GOAL_X - x, 40 - y
        spot = {"distance": np.hypot(dx_, dy_), "angle": np.arctan2(8 * dx_, dx_ ** 2 + dy_ ** 2 - 16) % np.pi,
                "is_header": 0, "is_free_kick": 0, "first_time": 0, "under_pressure": 0,
                "defenders_in_cone": 1, "gk_off_line": 1.5}
        v = full.predict_proba(pd.DataFrame([spot])[F.FULL])[0, 1]
        pitch.scatter(x, y, s=12, color="#222", ax=ax, zorder=3)
        pitch.text(x - 1.6, y, f"{v:.2f}", ax=ax, fontsize=8, ha="center", va="top", color="#111", zorder=3)
    fig.colorbar(hm, ax=ax, fraction=0.035, pad=0.02, label="xG")
    ax.set_title("Model B: foot shot, open play, 1 defender in the way", fontsize=11)
    fig.savefig(OUT / "xg_surface.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved figures and model to {OUT}")


if __name__ == "__main__":
    main()
