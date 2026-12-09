"""Pure-logic tests for the data pipeline (no network)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from graphxg.data.load_statsbomb import filter_shots


def _fake_shots():
    return pd.DataFrame(
        {
            "shot_type": ["Open Play", "Open Play", "Penalty", "Free Kick"],
            "shot_outcome": ["Goal", "Saved", "Goal", "Off T"],
            "shot_first_time": [True, None, False, None],
            "under_pressure": [None, True, None, None],
        }
    )


def test_open_play_only_drops_everything_else():
    out = filter_shots(_fake_shots(), open_play_only=True, exclude_penalties=True)
    assert len(out) == 2
    assert set(out["shot_type"]) == {"Open Play"}


def test_exclude_penalties_keeps_free_kicks_when_not_open_play_only():
    out = filter_shots(_fake_shots(), open_play_only=False, exclude_penalties=True)
    assert "Penalty" not in set(out["shot_type"])
    assert "Free Kick" in set(out["shot_type"])


def test_goal_label_and_bool_coercion():
    out = filter_shots(_fake_shots(), open_play_only=True, exclude_penalties=True)
    assert out["goal"].tolist() == [1, 0]
    assert out["first_time"].dtype == bool
    assert out["under_pressure"].dtype == bool


# --- data-backed invariants we verified on WC2022 (skips if cache absent) ---
CACHE = Path(__file__).resolve().parents[1] / "data/raw/shots_43_106.parquet"


@pytest.mark.skipif(not CACHE.exists(), reason="WC2022 cache not downloaded")
def test_shooter_never_in_freeze_frame_and_gk_always_present():
    df = pd.read_parquet(CACHE)
    op = df[df["shot_type"] == "Open Play"]
    for _, r in op.iterrows():
        ff = json.loads(r["shot_freeze_frame"])
        assert ff, "freeze frame unexpectedly empty"
        loc = list(r["location"])
        assert not any(p.get("location") == loc for p in ff), "shooter found inside frame"
        assert any(
            "Goalkeeper" in (p.get("position") or {}).get("name", "") for p in ff
        ), "no goalkeeper in frame"
