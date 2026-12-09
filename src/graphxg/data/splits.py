"""Match-level train/val/test split, stratified by competition.

CRITICAL: we split by MATCH, never by shot. Two shots from the same match share
defenders, game state and camera — putting one in train and one in test leaks.
Stratifying by competition keeps each competition's proportion steady across
splits so no split is dominated by one tournament's style.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def match_level_split(
    shots: pd.DataFrame,
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    stratify_by: str = "competition_name",
    seed: int = 42,
) -> pd.DataFrame:
    """Return `shots` with a new 'split' column in {train, val, test}.

    Matches (not shots) are partitioned; stratification is applied within each
    competition so fractions hold per competition.
    """
    rng = np.random.default_rng(seed)
    assignments: dict[int, str] = {}

    for _, grp in shots.groupby(stratify_by):
        match_ids = grp["match_id"].unique()
        rng.shuffle(match_ids)
        n = len(match_ids)
        n_test = max(1, round(n * test_frac)) if n > 2 else 0
        n_val = max(1, round(n * val_frac)) if n - n_test > 2 else 0
        for i, mid in enumerate(match_ids):
            if i < n_test:
                assignments[mid] = "test"
            elif i < n_test + n_val:
                assignments[mid] = "val"
            else:
                assignments[mid] = "train"

    out = shots.copy()
    out["split"] = out["match_id"].map(assignments)
    return out


def split_report(shots: pd.DataFrame) -> pd.DataFrame:
    """Shots, matches and goal-rate per split — the leakage sanity check."""
    rows = []
    for name, g in shots.groupby("split"):
        rows.append({
            "split": name,
            "matches": g["match_id"].nunique(),
            "shots": len(g),
            "goal_rate": round(g["goal"].mean(), 3),
        })
    rep = pd.DataFrame(rows).set_index("split")
    # Assert disjoint matches across splits (hard guarantee against leakage).
    by_split = {n: set(g["match_id"]) for n, g in shots.groupby("split")}
    names = list(by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (by_split[names[i]] & by_split[names[j]]), "match leak across splits!"
    return rep
