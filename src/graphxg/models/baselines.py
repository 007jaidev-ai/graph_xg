"""Phase 2 baselines: B1 LogReg, B2 XGBoost, B3 StatsBomb xG.

Run:  python -m graphxg.models.baselines
All three fit on train, tune on val, report on the held-out test split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from graphxg.evaluate import evaluate_predictions, reliability_diagram, results_table
from graphxg.tracking import log_run

ROOT = Path(__file__).resolve().parents[3]

# B1 uses only shooter geometry + body part (the classic textbook xG).
B1_NUM = ["dist_to_goal", "shot_angle"]
B1_CAT = ["shot_body_part"]

# B2 uses the full hand-crafted conventional set (geometry + context + assist + positional).
B2_FEATURES = [
    "dist_to_goal", "shot_angle",
    "n_players_visible", "n_teammates", "n_opponents", "n_defenders_in_cone",
    "n_def_within_2u", "n_def_within_5u", "n_def_within_10u", "nearest_defender_dist",
    "gk_dist_to_goal", "gk_dist_to_shot_line", "gk_x", "gk_y",
    "first_time", "under_pressure", "is_one_on_one", "is_open_goal", "aerial_won",
    "is_assisted", "assist_is_cross", "assist_is_cutback", "assist_is_through_ball",
    "assist_height", "assist_length", "assist_angle",
]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate(p_val, y_val, p_test):
    """Fit Platt (sigmoid) and isotonic on val; return (winner, calibrated_test_probs).

    Winner = lower Brier on val. Both maps are monotonic, so ROC-AUC is preserved
    (the calibrated model ranks shots identically to the raw model).
    """
    y_val = np.asarray(y_val).astype(int)

    platt = LogisticRegression(max_iter=1000).fit(_logit(p_val), y_val)
    platt_val = platt.predict_proba(_logit(p_val))[:, 1]
    platt_test = platt.predict_proba(_logit(p_test))[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(p_val, float), y_val)
    iso_val = iso.predict(np.asarray(p_val, float))
    iso_test = iso.predict(np.asarray(p_test, float))

    cands = {
        "platt": (brier_score_loss(y_val, platt_val), platt_test),
        "isotonic": (brier_score_loss(y_val, iso_val), iso_test),
    }
    # Platt is the robust default: strictly monotonic (preserves AUC exactly) and
    # it doesn't overfit small val the way isotonic does. We do NOT auto-select by
    # val-Brier — that's in-sample-biased toward isotonic's overfitting (isotonic
    # always fits the val it's scored on better, then generalizes worse).
    name = "platt"
    print(f"[calibration] platt val-Brier {cands['platt'][0]:.4f} | "
          f"isotonic val-Brier {cands['isotonic'][0]:.4f} (overfits val) -> using platt")
    return name, cands[name][1]


def load() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data/processed/shots.parquet")
    df["shot_statsbomb_xg"] = df["shot_statsbomb_xg"].astype(float)
    return df


def main() -> dict:
    df = load()
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    y_tr, y_va, y_te = tr.goal.values, va.goal.values, te.goal.values
    results, curves = {}, {}

    # --- B1: logistic regression ---
    pre = ColumnTransformer([
        ("num", StandardScaler(), B1_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), B1_CAT),
    ])
    b1 = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000))])
    b1.fit(tr[B1_NUM + B1_CAT], y_tr)
    p1 = b1.predict_proba(te[B1_NUM + B1_CAT])[:, 1]
    results["B1_logreg"] = evaluate_predictions(y_te, p1)
    curves["B1 logreg"] = (y_te, p1)

    # --- B2: XGBoost on full positional feature set ---
    b2 = XGBClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, min_child_weight=5,
        eval_metric="logloss", early_stopping_rounds=40, n_jobs=4,
    )
    b2.fit(tr[B2_FEATURES], y_tr, eval_set=[(va[B2_FEATURES], y_va)], verbose=False)
    p2 = b2.predict_proba(te[B2_FEATURES])[:, 1]
    results["B2_xgboost"] = evaluate_predictions(y_te, p2)
    curves["B2 xgboost"] = (y_te, p2)

    # --- B2b: post-hoc calibration fit on VAL (ranking preserved, probs corrected) ---
    p2_val = b2.predict_proba(va[B2_FEATURES])[:, 1]
    method, p2c = calibrate(p2_val, y_va, p2)
    results["B2_xgboost_cal"] = evaluate_predictions(y_te, p2c)
    curves[f"B2 cal ({method})"] = (y_te, p2c)

    # --- B3: StatsBomb's own xG (no training) ---
    p3 = te["shot_statsbomb_xg"].values
    results["B3_statsbomb"] = evaluate_predictions(y_te, p3)
    curves["B3 statsbomb"] = (y_te, p3)

    print("\n=== Baseline results (test split; lower Brier = better) ===")
    print(results_table(results))

    reliability_diagram(curves, ROOT / "results/baselines_reliability.png")
    for name, m in results.items():
        log_run(name, {"features": B2_FEATURES if "xgb" in name else B1_NUM + B1_CAT}, m)

    # Feature importance peek for B2 (what the trees leaned on).
    imp = pd.Series(b2.feature_importances_, index=B2_FEATURES).sort_values(ascending=False)
    print("\nTop B2 features:\n", imp.head(10).round(3).to_string())
    return results


if __name__ == "__main__":
    main()
