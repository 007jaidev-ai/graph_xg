"""Tests for feature engineering: GK/cone handling, assist flags, geometry."""
import math

from graphxg.data.features import (
    goal_angle, handcrafted_features, in_triangle, POST_A, POST_B,
)


def _shot(**overrides):
    """A central shot from (100,40); GK + one outfield defender both in the cone."""
    row = {
        "location": [100.0, 40.0],
        "shot_freeze_frame": [
            {"location": [118.0, 40.0], "position": {"name": "Goalkeeper"}, "teammate": False},
            {"location": [110.0, 40.0], "position": {"name": "Center Back"}, "teammate": False},
            {"location": [100.0, 30.0], "position": {"name": "Striker"}, "teammate": True},
        ],
    }
    row.update(overrides)
    return row


def test_gk_excluded_from_cone_count_but_counted_as_opponent():
    f = handcrafted_features(_shot())
    # GK and the center back are both geometrically in the cone, but the GK must
    # NOT be in the outfield cone count.
    assert f["n_defenders_in_cone"] == 1
    assert f["n_opponents"] == 2            # GK + CB
    assert f["gk_dist_to_goal"] < 900       # keeper located


def test_assist_flags_parse():
    f = handcrafted_features(_shot(
        is_assisted=1, pass_cross=True, pass_cut_back=None,
        pass_technique="Through Ball", pass_height="High Pass",
        pass_length=22.0, pass_angle=0.4,
    ))
    assert f["is_assisted"] == 1.0
    assert f["assist_is_cross"] == 1.0
    assert f["assist_is_cutback"] == 0.0
    assert f["assist_is_through_ball"] == 1.0
    assert f["assist_height"] == 3.0        # High Pass -> 3
    assert f["assist_length"] == 22.0


def test_unassisted_shot_has_zero_flags_and_nan_length():
    f = handcrafted_features(_shot())        # no pass_* provided
    assert f["is_assisted"] == 0.0
    assert f["assist_is_cross"] == 0.0
    assert math.isnan(f["assist_length"])    # NaN -> XGBoost handles natively


def test_geometry_angle_and_triangle():
    # Closer central shot subtends a wider goal angle than a far one.
    assert goal_angle((110, 40)) > goal_angle((80, 40))
    # A point between shooter and goal on the central line is inside the cone.
    assert in_triangle((110, 40), (100, 40), POST_A, POST_B)
    # A point behind the shooter is outside the cone.
    assert not in_triangle((90, 40), (100, 40), POST_A, POST_B)
