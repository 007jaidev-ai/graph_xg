# Graph xG

Positional **Expected Goals (xG)** where each shot is a *graph* — players are nodes,
spatial relationships are edges — trained with a **GATv2** on StatsBomb open
freeze-frame data. Goal: beat strong baselines and stay interpretable, with two
interactive demos (a drag-players Pitch Sandbox, and a stretch EA FC overlay).

Runs **fully locally on CPU** — shot graphs are tiny (≤22 nodes), so a GATv2
trains in minutes without a GPU.

## Status
- [x] Phase 0 — setup (venv, deps, repo skeleton)
- [x] Phase 1 — data pipeline (StatsBomb → `shots.parquet`); pilot = WC2022, 1382 open-play shots
- [ ] Phase 1b — scale pull to all open competitions
- [ ] Phase 2 — baselines (LR, XGBoost, StatsBomb xG)
- [ ] Phase 3 — GATv2
- [ ] Phase 4 — ablations
- [ ] Phase 5 — interpretability
- [ ] Phase 6 — Pitch Sandbox (Streamlit)
- [ ] Phase 7 — EA FC overlay (stretch)

## Decisions (locked 2026-12-09)
- **Scope:** start small (World Cup 2022) → scale to all open comps later.
- **Shots:** open play only; penalties excluded; free kicks/corners dropped for v1.
- **Split:** by match (never by shot), stratified by competition. Seed 42.
- **Metrics:** Brier (primary), ROC-AUC, log-loss, reliability diagram.
- **Tracking:** local `results/*.json` + summary CSV (W&B-ready).

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pytest                          # Phase 0 done when this passes
```

## Layout
```
configs/           yaml per experiment
data/raw|processed gitignored statsbomb cache + shots.parquet
src/graphxg/
  data/            load_statsbomb, features, build_graphs, splits
  models/          baselines, gnn
  train.py evaluate.py explain.py
  viz/pitch.py
apps/sandbox|fc_overlay
results/ tests/ notebooks/
```
