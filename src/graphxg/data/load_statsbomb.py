"""Phase 1 — pull StatsBomb open data, filter to shots, extract freeze frames.

Design notes
------------
* StatsBomb coordinates: pitch 120 x 80, the team in possession always attacks
  toward x=120. Goal centre = (120, 40). Freeze-frame player locations share
  that frame, so "attack toward +x" is already true — no flipping needed.
* Freeze frame is a list of {location, player, position, teammate}. The SHOOTER
  (the actor) is handled inconsistently across data versions, so we verify and
  inject a shooter node explicitly in features/build_graphs (not here).
* Everything is cached to data/raw so we never re-download in a loop.

This module only *loads and filters* — feature engineering lives in features.py.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

# statsbombpy is chatty about open-data on every call; quiet it.
warnings.filterwarnings("ignore")
try:
    from statsbombpy import sb
    from statsbombpy.api_client import NoAuthWarning  # type: ignore

    warnings.simplefilter("ignore", NoAuthWarning)
except Exception:  # pragma: no cover - import guard
    from statsbombpy import sb  # noqa: F811


GOAL_CENTER = (120.0, 40.0)
PITCH_LEN, PITCH_WID = 120.0, 80.0

# Shot-type values in StatsBomb: Open Play, Free Kick, Penalty, Corner, Kick Off.
OPEN_PLAY = "Open Play"

# Columns we keep per shot. Some may be absent in a given match -> filled later.
SHOT_COLS = [
    "id",
    "match_id",
    "competition_name",
    "season_name",
    "team",
    "player",
    "minute",
    "location",            # [x, y] of the shot
    "shot_statsbomb_xg",
    "shot_type",
    "shot_outcome",
    "shot_body_part",
    "shot_technique",
    "shot_first_time",
    "shot_one_on_one",     # StatsBomb's own 1v1-vs-keeper flag
    "shot_open_goal",
    "shot_aerial_won",
    "under_pressure",
    "play_pattern",
    "position",            # shooter's role (Striker, Right Wing, ...)
    "second",
    "shot_key_pass_id",    # link to the assisting pass -> assist features
    "shot_freeze_frame",   # list[dict] -> JSON string for parquet
    "shot_end_location",   # [x,y,z] ball end -> JSON; LEAKAGE, never a feature
]

# Assist (key-pass) features we attach per shot. Pulled from the pass event the
# shot's shot_key_pass_id points to (same match events df). Missing -> defaults.
ASSIST_COLS = [
    "pass_height", "pass_cross", "pass_cut_back",
    "pass_technique", "pass_length", "pass_angle",
]


def _cache_path(raw_dir: Path, name: str) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir / name


def get_competitions(raw_dir: Path) -> pd.DataFrame:
    """All open competitions/seasons (cached)."""
    fp = _cache_path(raw_dir, "competitions.parquet")
    if fp.exists():
        return pd.read_parquet(fp)
    comps = sb.competitions()
    comps.to_parquet(fp, index=False)
    return comps


def resolve_competition(raw_dir: Path, competition_id: int, season_id: int) -> dict:
    """Confirm a (competition_id, season_id) exists; return its human names."""
    comps = get_competitions(raw_dir)
    row = comps[
        (comps["competition_id"] == competition_id)
        & (comps["season_id"] == season_id)
    ]
    if row.empty:
        raise ValueError(
            f"competition_id={competition_id} season_id={season_id} not in open data. "
            f"Available sample:\n{comps[['competition_id','season_id','competition_name','season_name']].head(20)}"
        )
    r = row.iloc[0]
    return {
        "competition_id": competition_id,
        "season_id": season_id,
        "competition_name": r["competition_name"],
        "season_name": r["season_name"],
    }


def _assist_lookup(events: pd.DataFrame) -> dict:
    """event id -> {pass feature: value} for every pass (missing cols tolerated)."""
    passes = events[events["type"] == "Pass"] if "type" in events.columns else events.iloc[0:0]
    cols = [c for c in ASSIST_COLS if c in passes.columns]
    lookup: dict = {}
    for eid, row in passes.set_index("id")[cols].iterrows():
        lookup[eid] = {c: row.get(c) for c in cols}
    return lookup


def _shots_for_match(match_id: int, comp_name: str, season_name: str) -> pd.DataFrame:
    events = sb.events(match_id=match_id)
    if "type" not in events.columns:
        return pd.DataFrame()
    shots = events[events["type"] == "Shot"].copy()
    if shots.empty:
        return shots
    shots["match_id"] = match_id
    shots["competition_name"] = comp_name
    shots["season_name"] = season_name
    # Ensure every expected column exists (missing ones vary by match).
    for c in SHOT_COLS:
        if c not in shots.columns:
            shots[c] = None
    shots = shots[SHOT_COLS].copy()

    # Attach assist features via the key pass (same-match pass events).
    assists = _assist_lookup(events)
    for c in ASSIST_COLS:
        shots[c] = shots["shot_key_pass_id"].map(lambda k: (assists.get(k) or {}).get(c))
    shots["is_assisted"] = shots["shot_key_pass_id"].notna().astype(int)

    # Serialize list-valued columns to JSON strings so parquet is happy.
    for col in ("shot_freeze_frame", "shot_end_location"):
        shots[col] = shots[col].apply(
            lambda v: json.dumps(v) if isinstance(v, list) else json.dumps(None)
        )
    return shots


def load_competition_shots(
    raw_dir: Path,
    competition_id: int,
    season_id: int,
) -> pd.DataFrame:
    """All shots (any type) for one competition-season, cached to data/raw."""
    meta = resolve_competition(raw_dir, competition_id, season_id)
    fp = _cache_path(raw_dir, f"shots_v2_{competition_id}_{season_id}.parquet")
    if fp.exists():
        return pd.read_parquet(fp)

    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    frames = []
    for mid in matches["match_id"].tolist():
        try:
            frames.append(
                _shots_for_match(mid, meta["competition_name"], meta["season_name"])
            )
        except Exception as e:  # keep going; report at the end
            print(f"  ! match {mid} failed: {e}")
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    out.to_parquet(fp, index=False)
    return out


def filter_shots(
    df: pd.DataFrame,
    open_play_only: bool = True,
    exclude_penalties: bool = True,
) -> pd.DataFrame:
    """Apply the locked shot-selection rules; add a binary `goal` label."""
    out = df.copy()
    if exclude_penalties:
        out = out[out["shot_type"] != "Penalty"]
    if open_play_only:
        out = out[out["shot_type"] == OPEN_PLAY]
    out["goal"] = (out["shot_outcome"] == "Goal").astype(int)
    out["first_time"] = out["shot_first_time"].fillna(False).astype(bool)
    out["under_pressure"] = out["under_pressure"].fillna(False).astype(bool)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    # Smoke test (Phase 0 "done when"): one competition's shots load.
    import yaml

    root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((root / "configs" / "base.yaml").read_text())
    raw = root / cfg["data"]["raw_cache_dir"]

    comp = cfg["data"]["competitions"][0]
    print(f"Loading shots for {comp['name']} ...")
    raw_shots = load_competition_shots(raw, comp["competition_id"], comp["season_id"])
    print(f"  raw shots (all types): {len(raw_shots)}")
    print("  shot_type counts:\n", raw_shots["shot_type"].value_counts())

    shots = filter_shots(raw_shots, **{
        "open_play_only": cfg["shots"]["open_play_only"],
        "exclude_penalties": cfg["shots"]["exclude_penalties"],
    })
    gr = shots["goal"].mean() if len(shots) else float("nan")
    print(f"  open-play shots: {len(shots)} | goal rate: {gr:.3f}")
    print(f"  mean StatsBomb xG: {shots['shot_statsbomb_xg'].astype(float).mean():.4f}")
    print("OK")
