"""Phase 1 EDA — counts, distributions and data-integrity checks.

Headless: writes results/eda/eda_overview.png + results/eda/summary.md.
Run:  python notebooks/eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eda"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/shots.parquet")
    df["shot_statsbomb_xg"] = df["shot_statsbomb_xg"].astype(float)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("# Graph xG - EDA (Phase 1)\n")
    log(f"- shots (open play): **{len(df)}**")
    log(f"- matches: **{df['match_id'].nunique()}**")
    log(f"- competitions: {', '.join(sorted(df['competition_name'].unique()))}")
    log(f"- overall goal rate: **{df['goal'].mean():.3f}** | mean StatsBomb xG: **{df['shot_statsbomb_xg'].mean():.3f}**\n")

    # freeze-frame completeness
    n_players = df["n_players_visible"]
    log("## Freeze-frame visibility")
    log(f"- players visible/shot: min {n_players.min()}, max {n_players.max()}, "
        f"mean {n_players.mean():.1f}, median {int(n_players.median())}")
    log(f"- shots with a GK located: {(df['gk_dist_to_goal'] < 900).mean()*100:.1f}%\n")

    # goal rate by distance (signal check)
    log("## Goal rate by distance band (StatsBomb units)")
    bins = [0, 6, 12, 18, 24, 120]
    labels = ["0-6", "6-12", "12-18", "18-24", "24+"]
    df["dband"] = pd.cut(df["dist_to_goal"], bins=bins, labels=labels, right=False)
    gr = df.groupby("dband", observed=True).agg(
        shots=("goal", "size"), goal_rate=("goal", "mean"), sb_xg=("shot_statsbomb_xg", "mean"))
    log(gr.round(3).to_string())
    log("")

    # calibration of StatsBomb xg vs actual (data-integrity check)
    log("## StatsBomb xG calibration (sanity: predicted ≈ observed)")
    df["xgband"] = pd.cut(df["shot_statsbomb_xg"], bins=[0, .05, .1, .2, .4, 1.0])
    cal = df.groupby("xgband", observed=True).agg(
        shots=("goal", "size"), mean_pred=("shot_statsbomb_xg", "mean"), observed=("goal", "mean"))
    log(cal.round(3).to_string())
    log("")

    # ---- figure ----
    fig = plt.figure(figsize=(15, 9))

    ax1 = fig.add_subplot(2, 3, 1)
    pitch = Pitch(pitch_type="statsbomb", half=True, line_color="#444")
    pitch.draw(ax=ax1)
    goals = df[df["goal"] == 1]
    miss = df[df["goal"] == 0]
    xs = df["location"].apply(lambda l: l[0]); ys = df["location"].apply(lambda l: l[1])
    ax1.scatter(xs[df["goal"] == 0], ys[df["goal"] == 0], s=8, c="#bbb", alpha=.5, label="no goal")
    ax1.scatter(xs[df["goal"] == 1], ys[df["goal"] == 1], s=14, c="#d62728", alpha=.8, label="goal")
    ax1.set_title("Open-play shot locations"); ax1.legend(loc="lower center", fontsize=7)

    ax2 = fig.add_subplot(2, 3, 2)
    ax2.bar(range(len(gr)), gr["goal_rate"], alpha=.7, label="observed")
    ax2.plot(range(len(gr)), gr["sb_xg"], "o-", c="k", label="SB xG")
    ax2.set_xticks(range(len(gr))); ax2.set_xticklabels(gr.index, rotation=0, fontsize=8)
    ax2.set_title("Goal rate vs distance band"); ax2.set_ylabel("rate"); ax2.legend(fontsize=7)

    ax3 = fig.add_subplot(2, 3, 3)
    ax3.hist(n_players, bins=range(0, 22), color="#1f77b4", alpha=.8)
    ax3.set_title("Players visible per freeze frame"); ax3.set_xlabel("players"); ax3.set_ylabel("shots")

    ax4 = fig.add_subplot(2, 3, 4)
    mx = df["shot_statsbomb_xg"]
    ax4.plot([0, 1], [0, 1], "--", c="#999")
    ax4.scatter(cal["mean_pred"], cal["observed"], s=40, c="#2ca02c")
    ax4.set_xlim(0, .6); ax4.set_ylim(0, .6)
    ax4.set_title("SB xG reliability"); ax4.set_xlabel("predicted"); ax4.set_ylabel("observed")

    ax5 = fig.add_subplot(2, 3, 5)
    cone = df.groupby("n_defenders_in_cone", observed=True)["goal"].agg(["size", "mean"])
    cone = cone[cone["size"] >= 10]
    ax5.plot(cone.index, cone["mean"], "o-", c="#9467bd")
    ax5.set_title("Goal rate vs defenders in shot cone"); ax5.set_xlabel("defenders in cone"); ax5.set_ylabel("goal rate")

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.hist(df["shot_angle"] * 180 / np.pi, bins=30, color="#ff7f0e", alpha=.8)
    ax6.set_title("Shot angle distribution"); ax6.set_xlabel("goal angle (deg)"); ax6.set_ylabel("shots")

    fig.suptitle("Graph xG — WC2022 open-play EDA", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "eda_overview.png", dpi=110)
    log(f"figure -> {OUT / 'eda_overview.png'}")

    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
