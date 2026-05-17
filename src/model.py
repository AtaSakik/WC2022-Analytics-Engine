"""Expected Goals (xG) model — trained on real StatsBomb shots.

A gradient-boosted classifier is trained on shot features (including
defensive context derived from freeze-frames) and passed through isotonic
calibration. The model output is also benchmarked against StatsBomb's own
xG figures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split

FEATURES = [
    "distance", "angle", "is_header", "is_other_bp", "is_volley",
    "first_time", "under_pressure", "defenders_in_cone",
    "gk_dist", "nearest_def", "from_corner", "from_free_kick",
    "from_counter", "in_penalty_area", "in_6yard_box", "is_assisted",
]

# Human-readable labels for the feature-importance chart
FEATURE_LABELS = {
    "distance":          "Distance to goal",
    "angle":             "Shot angle",
    "is_header":         "Header",
    "is_other_bp":       "Other body part",
    "is_volley":         "Volley / overhead kick",
    "first_time":        "First-time shot",
    "under_pressure":    "Under pressure",
    "defenders_in_cone": "Defenders in shot cone",
    "gk_dist":           "Goalkeeper distance",
    "nearest_def":       "Nearest defender",
    "from_corner":       "From corner",
    "from_free_kick":    "From free kick",
    "from_counter":      "From counter-attack",
    "in_penalty_area":   "In penalty area",
    "in_6yard_box":      "In 6-yard box",
    "is_assisted":       "Key-pass assisted",
}

_VOLLEY = {"Volley", "Half Volley", "Overhead Kick", "Diving Header"}


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Build the model input matrix from the raw shot table."""
    f = pd.DataFrame(index=shots.index)
    f["distance"] = shots["distance"]
    f["angle"] = shots["angle"]
    f["is_header"] = (shots["body_part"] == "Head").astype(int)
    f["is_other_bp"] = (shots["body_part"] == "Other").astype(int)
    f["is_volley"] = shots["technique"].isin(_VOLLEY).astype(int)
    f["first_time"] = shots["first_time"]
    f["under_pressure"] = shots["under_pressure"]
    f["defenders_in_cone"] = shots["defenders_in_cone"]
    f["gk_dist"] = shots["gk_dist"]
    f["nearest_def"] = shots["nearest_def"]
    f["from_corner"] = (shots["play_pattern"] == "From Corner").astype(int)
    f["from_free_kick"] = (
        shots["play_pattern"] == "From Free Kick").astype(int)
    f["from_counter"] = (shots["play_pattern"] == "From Counter").astype(int)
    f["in_penalty_area"] = shots["in_penalty_area"]
    f["in_6yard_box"] = shots["in_6yard_box"]
    f["is_assisted"] = shots["is_assisted"]
    return f


@dataclass
class XGModel:
    """A trained xG model and its validation output."""
    model: object = None
    metrics: dict = field(default_factory=dict)
    eval_data: dict = field(default_factory=dict)
    importances: pd.Series = None

    def predict(self, shots: pd.DataFrame) -> np.ndarray:
        """Assign a calibrated xG to each shot. Penalties get a fixed 0.79."""
        xg = self.model.predict_proba(build_features(shots))[:, 1]
        xg = np.where(shots["shot_type"].values == "Penalty", 0.79, xg)
        return np.round(xg, 4)


def train_xg_model(shots: pd.DataFrame, seed: int = 42) -> XGModel:
    """Train and evaluate the xG model on non-penalty shots."""
    data = shots[shots["shot_type"] != "Penalty"].copy()
    X = build_features(data)
    y = data["goal"].values

    X_tr, X_te, y_tr, y_te, sb_tr, sb_te = train_test_split(
        X, y, data["statsbomb_xg"].values,
        test_size=0.25, random_state=seed, stratify=y)

    base = GradientBoostingClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.05,
        subsample=0.85, random_state=seed)
    clf = CalibratedClassifierCV(base, method="isotonic", cv=5)
    clf.fit(X_tr, y_tr)

    p_te = clf.predict_proba(X_te)[:, 1]
    metrics = {
        "n_shots": int(len(data)),
        "auc": float(roc_auc_score(y_te, p_te)),
        "brier": float(brier_score_loss(y_te, p_te)),
        "log_loss": float(log_loss(y_te, p_te)),
        # StatsBomb's own model on the same test set
        "sb_auc": float(roc_auc_score(y_te, sb_te)),
        "sb_brier": float(brier_score_loss(y_te, sb_te)),
        # Agreement between the two models
        "agreement_corr": float(np.corrcoef(p_te, sb_te)[0, 1]),
        "agreement_mae": float(np.abs(p_te - sb_te).mean()),
    }

    fpr, tpr, _ = roc_curve(y_te, p_te)
    frac_pos, mean_pred = calibration_curve(y_te, p_te, n_bins=10,
                                            strategy="quantile")
    imps = np.mean([est.estimator.feature_importances_
                    for est in clf.calibrated_classifiers_], axis=0)
    readable = [FEATURE_LABELS.get(f, f) for f in FEATURES]
    importances = pd.Series(imps, index=readable).sort_values()

    return XGModel(
        model=clf, metrics=metrics, importances=importances,
        eval_data={
            "fpr": fpr, "tpr": tpr,
            "cal_pred": mean_pred, "cal_true": frac_pos,
            "p_test": p_te, "sb_test": sb_te, "y_test": y_te,
        },
    )
