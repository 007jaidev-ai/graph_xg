"""Phase 3 — convert shots into PyG graphs. Edge modes: knn (k) or full.

Nodes = players (shooter at index 0). Node features from features.node_features (12).
Edges built with sklearn kNN (no torch-cluster: avoids a compiled dep + SAC risk)
or fully-connected. Edge attr = [dist/100, sin(angle), cos(angle)] (edge_dim=3).
Graph-level readout vector stored as `u` (33). Label `y`.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data

from graphxg.data.features import (
    GOAL_CENTER, NODE_FEATURE_NAMES, graph_level_features, node_features,
)

SHOOTER_COL = NODE_FEATURE_NAMES.index("is_shooter")
EDGE_DIM = 3          # base edges [dist, sin, cos]; +1 (goal-ward gain) when directional

# v3b phase map (owner's): play_pattern -> phase; phase -> k set in config/train.
PHASE_OF = {
    "Regular Play": "possession", "From Throw In": "possession",
    "From Goal Kick": "possession", "From Keeper": "possession", "Other": "possession",
    "From Counter": "counter",
    "From Free Kick": "pressing", "From Corner": "pressing",
}


def _edge_index(coords: np.ndarray, mode: str, k: int) -> np.ndarray:
    n = len(coords)
    if mode == "full":
        src = [i for i in range(n) for j in range(n) if i != j]
        dst = [j for i in range(n) for j in range(n) if i != j]
    else:  # knn (symmetric)
        k_eff = min(k, n - 1)
        if k_eff < 1:
            return np.array([[0], [0]], dtype=np.int64)  # lone node self-loop
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
        _, nbr = nn.kneighbors(coords)
        src, dst = [], []
        for i in range(n):
            for j in nbr[i, 1:]:  # skip self (col 0)
                src += [i, int(j)]
                dst += [int(j), i]
    return np.array([src, dst], dtype=np.int64)


def shot_to_graph(row, edge_mode: str = "knn", k: int = 6,
                  directional: bool = False, phase_k: dict | None = None) -> Data:
    feats, players = node_features(row)
    coords = np.array([[p.x, p.y] for p in players], dtype=float)
    if phase_k is not None:  # v3b: topology depends on game phase
        phase = PHASE_OF.get(row.get("play_pattern"), "possession")
        k = phase_k[phase]
    ei = _edge_index(coords, edge_mode, k)

    a, b = coords[ei[0]], coords[ei[1]]
    d = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    ang = np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
    cols = [d / 100.0, np.sin(ang), np.cos(ang)]
    if directional:  # v3a: signed goal-ward gain, + means the edge points toward goal
        dg = np.hypot(GOAL_CENTER[0] - coords[:, 0], GOAL_CENTER[1] - coords[:, 1])
        cols.append((dg[ei[0]] - dg[ei[1]]) / 100.0)
    eattr = np.stack(cols, axis=1)

    g = graph_level_features(row)
    return Data(
        x=torch.tensor(feats, dtype=torch.float32),
        edge_index=torch.tensor(ei, dtype=torch.long),
        edge_attr=torch.tensor(eattr, dtype=torch.float32),
        y=torch.tensor([float(row["goal"])], dtype=torch.float32),
        u=torch.tensor(g, dtype=torch.float32).unsqueeze(0),
    )


def mirror_row(row) -> dict:
    """Left-right mirror (y -> 80-y): pitch is symmetric. Doubles train data."""
    r = dict(row)
    loc = r["location"]
    r["location"] = [float(loc[0]), 80.0 - float(loc[1])]
    ff = r["shot_freeze_frame"]
    ff = json.loads(ff) if isinstance(ff, str) else (ff or [])
    r["shot_freeze_frame"] = [
        {**p, "location": [p["location"][0], 80.0 - p["location"][1]]} for p in ff
    ]
    pa = r.get("pass_angle")
    if pa is not None and pa == pa:  # not NaN
        r["pass_angle"] = -float(pa)
    return r


def build_split_graphs(df, edge_mode: str, k: int, augment: bool = False,
                       directional: bool = False, phase_k: dict | None = None) -> dict:
    """Return {split: [Data,...]}; augment mirrors the TRAIN split only."""
    out = {"train": [], "val": [], "test": []}
    for _, row in df.iterrows():
        out[row["split"]].append(shot_to_graph(row, edge_mode, k, directional, phase_k))
        if augment and row["split"] == "train":
            out["train"].append(shot_to_graph(mirror_row(row), edge_mode, k, directional, phase_k))
    return out


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[3]
    df = pd.read_parquet(root / "data/processed/shots.parquet")
    for mode, k in [("knn", 6), ("full", 0)]:
        g = build_split_graphs(df, mode, k, augment=False)
        ne = np.mean([d.num_nodes for d in g["train"][:200]])
        ee = np.mean([d.edge_index.shape[1] for d in g["train"][:200]])
        print(f"{mode} k={k}: train={len(g['train'])} val={len(g['val'])} test={len(g['test'])} "
              f"| mean nodes {ne:.1f} edges {ee:.0f}")
