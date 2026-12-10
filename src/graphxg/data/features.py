"""Phase 1/3 — feature engineering from a shot + its freeze frame.

Coordinate convention (StatsBomb): pitch 120 x 80 units, attack toward x=120.
Goal mouth spans y in [36, 44] on the x=120 line; centre = (120, 40).
We keep everything in StatsBomb units (≈ yards) — internally consistent and
football-legible ("a shot from ~18 units out"). Positions are additionally
normalised to [0,1] for node inputs; distances stay in units.

Three feature groups:
  * node_features(shot)      -> [n_nodes, 10] + per-node meta   (for the GNN)
  * graph_level_features()   -> fixed vector concatenated at readout
  * handcrafted_features()   -> scalar dict (Anzer & Bauer style, for XGBoost B2)

The SHOOTER is never inside the freeze frame (verified on WC2022), so we inject
it as a node at the shot location with is_shooter=1.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

# --- pitch geometry ---
GOAL_X = 120.0
GOAL_CENTER = (120.0, 40.0)
POST_A = (120.0, 36.0)
POST_B = (120.0, 44.0)
PITCH_LEN, PITCH_WID = 120.0, 80.0

NODE_FEATURE_NAMES = [
    "x_norm", "y_norm",
    "dx_to_shooter", "dy_to_shooter",      # relative vector -> gives the GNN direction
    "is_teammate", "is_gk", "is_shooter",
    "dist_to_goal",
    "angle_off_shot_line",                 # angle off the shooter's lane (0 for shooter)
    "dist_to_shooter", "in_shot_cone", "dist_to_shot_line",
]

# Graph-level readout vector (concatenated after pooling). Kept at parity with the
# B2 hand-crafted set so GNN-vs-B2 differences are about graph structure, not features.
GRAPH_FEATURE_NAMES = (
    [f"body_{b}" for b in ["Right Foot", "Left Foot", "Head", "Other"]]
    + [f"tech_{t}" for t in ["Normal", "Volley", "HalfVolley", "Lob", "Backheel", "DivingHeader", "OverheadKick"]]
    + [f"pat_{p}" for p in ["Regular", "Counter", "ThrowIn", "FreeKick", "Corner", "GoalKick", "Keeper", "Other"]]
    + ["first_time", "under_pressure", "shooter_dist_to_goal", "shooter_angle",
       "is_one_on_one", "is_open_goal", "aerial_won",
       "is_assisted", "assist_is_cross", "assist_is_cutback", "assist_is_through_ball",
       "assist_height", "assist_length", "assist_angle"]
)

# Fixed categorical vocabularies (StatsBomb enums) -> stable one-hot, no fitting,
# so train/test encodings can never drift. "other" catches anything unseen.
BODY_PARTS = ["Right Foot", "Left Foot", "Head", "Other"]
TECHNIQUES = ["Normal", "Volley", "Half Volley", "Lob", "Backheel", "Diving Header", "Overhead Kick"]
PLAY_PATTERNS = [
    "Regular Play", "From Counter", "From Throw In", "From Free Kick",
    "From Corner", "From Goal Kick", "From Keeper", "Other",
]


# ---------------------------------------------------------------- geometry
def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist_to_goal(p) -> float:
    return dist(p, GOAL_CENTER)


def goal_angle(p) -> float:
    """Angle (radians) subtended by the goal mouth at point p. 0 if degenerate."""
    va = (POST_A[0] - p[0], POST_A[1] - p[1])
    vb = (POST_B[0] - p[0], POST_B[1] - p[1])
    na = math.hypot(*va)
    nb = math.hypot(*vb)
    if na == 0 or nb == 0:
        return 0.0
    cos = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
    return math.acos(max(-1.0, min(1.0, cos)))


def _sign(p, a, b) -> float:
    return (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1])


def in_triangle(p, a, b, c) -> bool:
    """Is p inside triangle(a,b,c)? (shot cone = triangle(shooter, postA, postB))."""
    d1, d2, d3 = _sign(p, a, b), _sign(p, b, c), _sign(p, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def dist_to_line(p, a, b) -> float:
    """Perpendicular distance from p to the infinite line through a and b."""
    num = abs((b[1] - a[1]) * p[0] - (b[0] - a[0]) * p[1] + b[0] * a[1] - b[1] * a[0])
    den = math.hypot(b[1] - a[1], b[0] - a[0])
    return num / den if den else 0.0


# ---------------------------------------------------------------- parsing
@dataclass
class Player:
    x: float
    y: float
    teammate: bool
    is_gk: bool
    is_shooter: bool


def parse_players(shot_row) -> list[Player]:
    """Shooter (at shot location) + visible freeze-frame players."""
    loc = shot_row["location"]
    sx, sy = float(loc[0]), float(loc[1])
    players = [Player(sx, sy, teammate=True, is_gk=False, is_shooter=True)]

    ff = shot_row["shot_freeze_frame"]
    ff = json.loads(ff) if isinstance(ff, str) else (ff or [])
    for p in ff:
        px, py = float(p["location"][0]), float(p["location"][1])
        teammate = bool(p.get("teammate", False))
        pos = (p.get("position") or {}).get("name", "")
        is_gk = (pos == "Goalkeeper") and not teammate  # the DEFENDING keeper
        players.append(Player(px, py, teammate, is_gk, is_shooter=False))
    return players


def angle_off_shot_line(p, shooter, goal=GOAL_CENTER) -> float:
    """Angle (radians) between the shooter's lane (shooter->goal) and shooter->p.

    0 = player sits straight down the shooting lane; larger = further to the side.
    0 for the shooter itself. More meaningful for defenders than goal_angle.
    """
    v_lane = (goal[0] - shooter[0], goal[1] - shooter[1])
    v_p = (p[0] - shooter[0], p[1] - shooter[1])
    n1, n2 = math.hypot(*v_lane), math.hypot(*v_p)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v_lane[0] * v_p[0] + v_lane[1] * v_p[1]) / (n1 * n2)
    return math.acos(max(-1.0, min(1.0, cos)))


# ---------------------------------------------------------------- node features
def node_features(shot_row) -> tuple[np.ndarray, list[Player]]:
    players = parse_players(shot_row)
    shooter = players[0]
    s = (shooter.x, shooter.y)
    rows = []
    for pl in players:
        d_goal = dist_to_goal((pl.x, pl.y))
        d_shooter = dist((pl.x, pl.y), s)
        off_line = angle_off_shot_line((pl.x, pl.y), s)
        if pl.is_shooter:
            cone, d_line = 0.0, 0.0
        else:
            cone = float(in_triangle((pl.x, pl.y), s, POST_A, POST_B))
            d_line = dist_to_line((pl.x, pl.y), s, GOAL_CENTER)
        rows.append([
            pl.x / PITCH_LEN, pl.y / PITCH_WID,
            (pl.x - shooter.x) / PITCH_LEN, (pl.y - shooter.y) / PITCH_WID,
            float(pl.teammate), float(pl.is_gk), float(pl.is_shooter),
            d_goal, off_line, d_shooter, cone, d_line,
        ])
    return np.asarray(rows, dtype=np.float32), players


# ---------------------------------------------------------------- categoricals
def _onehot(value, vocab) -> list[float]:
    v = value if value in vocab else vocab[-1]  # last slot = "Other"/catch-all
    return [1.0 if c == v else 0.0 for c in vocab]


def _num0(v) -> float:
    """Numeric, NaN/missing -> 0.0 (neural nets can't ingest NaN, unlike XGBoost)."""
    f = _num(v)
    return 0.0 if f != f else f


def graph_level_features(shot_row) -> np.ndarray:
    loc = shot_row["location"]
    shooter = (float(loc[0]), float(loc[1]))
    feats = []
    feats += _onehot(shot_row.get("shot_body_part"), BODY_PARTS)
    feats += _onehot(shot_row.get("shot_technique"), TECHNIQUES)
    feats += _onehot(shot_row.get("play_pattern"), PLAY_PATTERNS)
    feats.append(_flag(shot_row.get("first_time")))
    feats.append(_flag(shot_row.get("under_pressure")))
    feats.append(dist_to_goal(shooter))
    feats.append(goal_angle(shooter))
    # --- parity with B2: context flags + assist/buildup ---
    feats.append(_flag(shot_row.get("shot_one_on_one")))
    feats.append(_flag(shot_row.get("shot_open_goal")))
    feats.append(_flag(shot_row.get("shot_aerial_won")))
    feats.append(_flag(shot_row.get("is_assisted")))
    feats.append(_flag(shot_row.get("pass_cross")))
    feats.append(_flag(shot_row.get("pass_cut_back")))
    feats.append(1.0 if shot_row.get("pass_technique") == "Through Ball" else 0.0)
    feats.append(_HEIGHT_ORD.get(shot_row.get("pass_height"), 0.0))
    feats.append(_num0(shot_row.get("pass_length")))
    feats.append(_num0(shot_row.get("pass_angle")))
    return np.asarray(feats, dtype=np.float32)


# ---------------------------------------------------------------- hand-crafted (B2)
_HEIGHT_ORD = {"Ground Pass": 1.0, "Low Pass": 2.0, "High Pass": 3.0}


def _flag(v) -> float:
    """StatsBomb bool-ish (True / None / NaN / False) -> 1.0 / 0.0."""
    if v is None:
        return 0.0
    try:
        if v != v:  # NaN
            return 0.0
    except Exception:
        pass
    return 1.0 if bool(v) else 0.0


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")  # XGBoost handles NaN natively (e.g. unassisted shots)


def handcrafted_features(shot_row) -> dict:
    """Scalar positional features for the XGBoost baseline (Anzer & Bauer style)."""
    players = parse_players(shot_row)
    shooter = players[0]
    s = (shooter.x, shooter.y)
    opps = [p for p in players if not p.teammate and not p.is_shooter]
    gk = next((p for p in players if p.is_gk), None)

    outfield = [p for p in opps if not p.is_gk]   # exclude the keeper (owner's call)
    opp_dists = [dist((p.x, p.y), s) for p in outfield]
    in_cone = [p for p in outfield if in_triangle((p.x, p.y), s, POST_A, POST_B)]

    feat = {
        # --- geometry ---
        "dist_to_goal": dist_to_goal(s),
        "shot_angle": goal_angle(s),
        # --- positional (freeze frame); GK excluded from outfield counts ---
        "n_players_visible": len(players) - 1,          # exclude shooter
        "n_teammates": sum(1 for p in players if p.teammate and not p.is_shooter),
        "n_opponents": len(opps),
        "n_defenders_in_cone": len(in_cone),            # OUTFIELD defenders only
        "n_def_within_2u": sum(1 for d in opp_dists if d <= 2),
        "n_def_within_5u": sum(1 for d in opp_dists if d <= 5),
        "n_def_within_10u": sum(1 for d in opp_dists if d <= 10),
        "nearest_defender_dist": min(opp_dists) if opp_dists else 999.0,
        "gk_dist_to_goal": dist_to_goal((gk.x, gk.y)) if gk else 999.0,
        "gk_dist_to_shot_line": dist_to_line((gk.x, gk.y), s, GOAL_CENTER) if gk else 999.0,
        "gk_x": gk.x if gk else -1.0,
        "gk_y": gk.y if gk else -1.0,
        # --- shot context (StatsBomb-provided) ---
        "first_time": _flag(shot_row.get("first_time")),
        "under_pressure": _flag(shot_row.get("under_pressure")),
        "is_one_on_one": _flag(shot_row.get("shot_one_on_one")),
        "is_open_goal": _flag(shot_row.get("shot_open_goal")),
        "aerial_won": _flag(shot_row.get("shot_aerial_won")),
        # --- assist / buildup (from the key pass) ---
        "is_assisted": _flag(shot_row.get("is_assisted")),
        "assist_is_cross": _flag(shot_row.get("pass_cross")),
        "assist_is_cutback": _flag(shot_row.get("pass_cut_back")),
        "assist_is_through_ball": 1.0 if shot_row.get("pass_technique") == "Through Ball" else 0.0,
        "assist_height": _HEIGHT_ORD.get(shot_row.get("pass_height"), 0.0),
        "assist_length": _num(shot_row.get("pass_length")),
        "assist_angle": _num(shot_row.get("pass_angle")),
    }
    return feat
