"""Phase 3 — train GATv2 across edge schemes; pick each variant's best pipeline.

Run:  python -m graphxg.train
Loops the edge_configs in base.yaml (knn k=4/6/8, full); same architecture each.
For every variant we fit raw / Platt / temperature calibration on VAL, select the
best-val-Brier option, and report it on TEST (all three shown for transparency).
Raw val+test logits are saved to results/gnn_logits.npz so calibration can be
re-explored later with no retrain.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from torch_geometric.loader import DataLoader

from graphxg.data.build_graphs import build_split_graphs
from graphxg.evaluate import evaluate_predictions, reliability_diagram, results_table
from graphxg.models.gnn import GraphXG
from graphxg.tracking import log_run

ROOT = Path(__file__).resolve().parents[2]


def _set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def _logits(model, loader):
    model.eval()
    zs, ys = [], []
    for batch in loader:
        zs.append(model(batch).numpy())
        ys.append(batch.y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


# ---- calibration (all monotonic => AUC unchanged; only Brier/log-loss move) ----
def _temperature(val_z, val_y, test_z):
    def nll(logT):
        T = np.exp(logT)
        p = np.clip(_sig(val_z / T), 1e-7, 1 - 1e-7)
        return -np.mean(val_y * np.log(p) + (1 - val_y) * np.log(1 - p))
    T = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
    return _sig(test_z / T), _sig(val_z / T), T


def _platt(val_z, val_y, test_z):
    lr = LogisticRegression(max_iter=1000).fit(val_z.reshape(-1, 1), val_y.astype(int))
    return (lr.predict_proba(test_z.reshape(-1, 1))[:, 1],
            lr.predict_proba(val_z.reshape(-1, 1))[:, 1])


def _best_pipeline(val_z, val_y, test_z):
    """Return (chosen_name, chosen_test_probs, candidates).

    We do NOT select by val-Brier: on a small val that is in-sample-biased toward
    Platt, which then generalizes worse (same reason baselines.calibrate avoids it).
    The robust default is temperature scaling: a single parameter, strictly monotonic
    (AUC preserved), and it cannot overfit the val the way Platt's 2-param fit does.
    If the raw net is already calibrated it recovers T~=1 (i.e. ~=raw).
    """
    cands = {}  # name -> (val_brier, test_probs)
    cands["raw"] = (brier_score_loss(val_y, np.clip(_sig(val_z), 1e-7, 1 - 1e-7)), _sig(test_z))
    t_test, t_val, _ = _temperature(val_z, val_y, test_z)
    cands["temp"] = (brier_score_loss(val_y, np.clip(t_val, 1e-7, 1 - 1e-7)), t_test)
    p_test, p_val = _platt(val_z, val_y, test_z)
    cands["platt"] = (brier_score_loss(val_y, np.clip(p_val, 1e-7, 1 - 1e-7)), p_test)
    chosen = "temp"
    return chosen, cands[chosen][1], cands


def train_one(cfg, graphs, edge_dim=3):
    g = cfg["gnn"]
    _set_seed(cfg["seed"])
    tr = DataLoader(graphs["train"], batch_size=g["batch"], shuffle=True)
    va = DataLoader(graphs["val"], batch_size=256)
    te = DataLoader(graphs["test"], batch_size=256)

    model = GraphXG(hidden=g["hidden"], heads=g["heads"], layers=g["layers"],
                    dropout=g["dropout"], edge_dim=edge_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=g["lr"], weight_decay=g["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=g["epochs"])
    lossf = nn.BCEWithLogitsLoss()

    best_brier, best_state, bad, ep = 1e9, None, 0, 0
    for ep in range(g["epochs"]):
        model.train()
        for batch in tr:
            opt.zero_grad()
            lossf(model(batch), batch.y).backward()
            opt.step()
        sched.step()
        zv, yv = _logits(model, va)
        vb = brier_score_loss(yv, np.clip(_sig(zv), 1e-7, 1 - 1e-7))
        if vb < best_brier - 1e-5:
            best_brier = vb
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= g["patience"]:
                break

    model.load_state_dict(best_state)
    val_z, val_y = _logits(model, va)
    test_z, test_y = _logits(model, te)
    return val_z, val_y, test_z, test_y, best_brier, ep + 1


def main():
    cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
    df = pd.read_parquet(ROOT / "data/processed/shots.parquet")
    df["shot_statsbomb_xg"] = df["shot_statsbomb_xg"].astype(float)

    results, curves, saved = {}, {}, {}
    for vc in cfg["gnn"]["v3_configs"]:
        name = vc["name"]
        directional = bool(vc.get("directional", False))
        phase_k = vc.get("phase_k")
        k = vc.get("k", 6)
        edge_dim = 4 if directional else 3
        tag = f"phase_k={phase_k}" if phase_k else f"k={k}"
        print(f"\n[{name}] building graphs ({tag}, dir={directional}) ...", flush=True)
        graphs = build_split_graphs(df, vc.get("edge_mode", "knn"), k,
                                    augment=cfg["gnn"]["augment_mirror"],
                                    directional=directional, phase_k=phase_k)
        print(f"[{name}] train={len(graphs['train'])}(aug) val={len(graphs['val'])} "
              f"test={len(graphs['test'])}; training ...", flush=True)
        val_z, val_y, test_z, test_y, vb, eps = train_one(cfg, graphs, edge_dim)
        saved.update({f"{name}_val_z": val_z, f"{name}_val_y": val_y,
                      f"{name}_test_z": test_z, f"{name}_test_y": test_y})

        chosen, test_p, cands = _best_pipeline(val_z, val_y, test_z)
        brk = {c: evaluate_predictions(test_y, probs, "")["brier"]
               for c, (_, probs) in cands.items()}
        m = evaluate_predictions(test_y, test_p, name)
        results[name], curves[name] = m, (test_y, test_p)
        print(f"[{name}] epoch {eps}, chosen={chosen} | test Brier raw {brk['raw']:.4f} "
              f"temp {brk['temp']:.4f} platt {brk['platt']:.4f} -> {m['brier']:.4f} "
              f"AUC {m['roc_auc']:.4f}", flush=True)
        log_run(name, {"directional": directional, "phase_k": phase_k, "k": k,
                       "calibration": chosen}, m)

    np.savez(ROOT / "results/gnn_v3_logits.npz", **saved)

    # combined table: fresh v3 + all prior GNN_* and baselines logged on disk
    for p in sorted((ROOT / "results").glob("*.json")):
        nm = p.stem
        if nm in results:
            continue
        if nm.startswith("GNN_") or nm in ("B1_logreg", "B2_xgboost", "B3_statsbomb"):
            results[nm] = json.loads(p.read_text())["metrics"]

    print("\n=== v3 (phase/direction) vs v1/v2 GNN vs baselines (test; lower Brier better) ===")
    print(results_table(results))
    reliability_diagram(curves, ROOT / "results/gnn_v3_reliability.png")


if __name__ == "__main__":
    main()
