"""Phase 1 entrypoint: raw StatsBomb -> processed/shots.parquet.

Produces one row per open-play shot with:
  * raw fields + freeze_frame JSON (kept for graph building in Phase 3)
  * hand-crafted scalar features (for the XGBoost baseline, Phase 2)
  * a match-level 'split' column (train/val/test)

Run:  python -m graphxg.data.make_dataset
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from graphxg.data.features import handcrafted_features
from graphxg.data.load_statsbomb import filter_shots, load_competition_shots
from graphxg.data.splits import match_level_split, split_report


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def build(config_path: str | Path = "configs/base.yaml") -> pd.DataFrame:
    root = _root()
    cfg = yaml.safe_load((root / config_path).read_text())
    raw_dir = root / cfg["data"]["raw_cache_dir"]
    proc_dir = root / cfg["data"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    # 1) load + concat all configured competitions (cached per comp)
    frames = []
    for comp in cfg["data"]["competitions"]:
        print(f"[load] {comp['name']}")
        frames.append(load_competition_shots(raw_dir, comp["competition_id"], comp["season_id"]))
    raw = pd.concat(frames, ignore_index=True)

    # 2) apply locked shot-selection rules
    shots = filter_shots(
        raw,
        open_play_only=cfg["shots"]["open_play_only"],
        exclude_penalties=cfg["shots"]["exclude_penalties"],
    )
    print(f"[filter] {len(raw)} raw -> {len(shots)} open-play shots")

    # 3) hand-crafted scalar features (one dict per shot -> columns)
    hc = pd.DataFrame([handcrafted_features(r) for _, r in shots.iterrows()]).reset_index(drop=True)
    hc = hc.drop(columns=[c for c in hc.columns if c in shots.columns])  # keep df's bool versions
    shots = pd.concat([shots.reset_index(drop=True), hc], axis=1)

    # 4) match-level split, stratified per tournament (Euro 2020 & 2024 share
    #    competition_name, so stratify on competition+season to balance all four).
    shots["competition_season"] = (
        shots["competition_name"].astype(str) + " " + shots["season_name"].astype(str)
    )
    shots = match_level_split(
        shots,
        test_frac=cfg["split"]["test_frac"],
        val_frac=cfg["split"]["val_frac"],
        stratify_by="competition_season",
        seed=cfg["seed"],
    )

    # 5) persist
    out_fp = proc_dir / "shots.parquet"
    shots.to_parquet(out_fp, index=False)
    print(f"[save] {out_fp}  ({len(shots)} shots, {shots.shape[1]} cols)")

    print("\n=== split report (match-level; goal rates should be comparable) ===")
    print(split_report(shots))
    print(f"\noverall goal rate: {shots['goal'].mean():.3f}"
          f" | mean StatsBomb xG: {shots['shot_statsbomb_xg'].astype(float).mean():.3f}")
    return shots


if __name__ == "__main__":
    build()
