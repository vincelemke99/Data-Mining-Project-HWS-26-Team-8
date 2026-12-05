"""Training-only decision procedures, calibration and positive-class metrics.

Roles are episode-disjoint. Hyperparameter search must use only ``base`` rows
from :func:`procedure_roles`; calibration and threshold labels are reserved.
The fitted base pipeline is never refitted after fitting a calibrator.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, fbeta_score, log_loss, matthews_corrcoef,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.utils.validation import check_is_fitted

from phase3_data import grouped_folds


def _aligned_inputs(X, y, groups):
    if not isinstance(X, pd.DataFrame) or X.index.name != "EVENT_ID":
        raise ValueError("Procedure input needs an EVENT_ID-indexed DataFrame.")
    if X.index.hasnans or not X.index.is_unique:
        raise ValueError("Procedure EVENT_IDs must be complete and unique.")
    for name, values in [("labels", y), ("groups", groups)]:
        if not isinstance(values, pd.Series) or not values.index.equals(X.index):
            raise ValueError(f"{name} must have exactly the input EVENT_ID index/order.")
        if values.isna().any():
            raise ValueError(f"Unknown {name} cannot enter a training procedure.")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Both binary classes are required in training.")


def procedure_roles(X, y, groups, *, calibration="none", tune_threshold=True, seed=42):
    """Reserve roles before tuning, using deterministic five-way grouped folds.

    ``none`` with threshold tuning: 4/5 base, 1/5 threshold. Calibrated with
    threshold tuning: 3/5 base, 1/5 calibration, 1/5 threshold. Calibration alone:
    4/5 base, 1/5 calibration. With neither, all rows are base. These fractions
    concern grouped folds and are approximate event fractions.
    """
    _aligned_inputs(X, y, groups)
    if calibration not in {"none", "sigmoid", "isotonic"}:
        raise ValueError("calibration must be none, sigmoid or isotonic.")
    role = pd.Series("base", index=X.index, name="procedure_role", dtype="string")
    if calibration == "none" and not tune_threshold:
        return role
    folds = grouped_folds(y, groups, n_splits=5, seed=seed)
    if tune_threshold:
        role.iloc[folds[4][1]] = "threshold"
        if calibration != "none":
            role.iloc[folds[3][1]] = "calibration"
    else:
        role.iloc[folds[4][1]] = "calibration"
    validate_roles(role, y, groups, calibration=calibration, tune_threshold=tune_threshold)
    return role


def validate_roles(roles, y, groups, *, calibration, tune_threshold):
    if not isinstance(roles, pd.Series) or not roles.index.equals(y.index):
        raise ValueError("Role assignments need exactly the current local EVENT_ID index.")
    expected = {"base"}
    if calibration != "none":
        expected.add("calibration")
    if tune_threshold:
        expected.add("threshold")
    if roles.isna().any() or set(roles.unique()) != expected:
        raise ValueError(f"Expected complete procedure roles {sorted(expected)}.")
    if pd.DataFrame({"group": groups, "role": roles}).groupby("group").role.nunique().gt(1).any():
        raise ValueError("Episodes overlap across procedure roles.")
    for name in expected:
        if set(y.loc[roles.eq(name)].unique()) != {0, 1}:
            raise ValueError(f"Both classes are required in procedure role {name}.")
    return True


def estimator_scores(estimator, X):
    """Orient every score towards class 1; margins are never probabilities."""
    classes = np.asarray(estimator.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("A fitted binary estimator with classes {0,1} is required.")
    positive = int(np.flatnonzero(classes == 1)[0])
    if hasattr(estimator, "predict_proba"):
        probability = np.asarray(estimator.predict_proba(X), dtype=float)[:, positive]
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid class-1 probabilities.")
        return {"raw_score": probability, "raw_score_kind": "probability",
                "score": probability, "score_kind": "probability",
                "probability": probability, "default_threshold": 0.5}
    if not hasattr(estimator, "decision_function"):
        raise TypeError("Estimator must expose predict_proba or decision_function.")
    values = np.asarray(estimator.decision_function(X), dtype=float)
    if values.ndim == 1:
        values = values if positive == 1 else -values
    elif values.ndim == 2 and values.shape[1] == 2:
        values = values[:, positive]
    else:
        raise ValueError("Unsupported binary decision_function shape.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite decision scores.")
    return {"raw_score": values, "raw_score_kind": "decision_function",
            "score": values, "score_kind": "decision_function",
            "probability": None, "default_threshold": 0.0}


def choose_threshold(y, score, selection_metric="f2"):
    """Maximize the declared positive-class metric; ties use highest threshold.

    Prediction is always ``score >= threshold``. Candidate cutoffs include every
    distinct score (including the all-positive cutoff) and an all-negative one.
    Undefinable precision/recall/F-scores use zero.
    """
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(y) != len(score) or not len(y) or not np.isfinite(score).all():
        raise ValueError("Finite aligned threshold scores are required.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both known classes are required for threshold learning.")
    precision, recall, thresholds = precision_recall_curve(y, score, pos_label=1)
    precision, recall = precision[:-1], recall[:-1]
    if selection_metric in {"f1", "f2"}:
        beta2 = 4.0 if selection_metric == "f2" else 1.0
        denominator = beta2 * precision + recall
        values = np.divide((1 + beta2) * precision * recall, denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
    elif selection_metric == "recall":
        values = recall
    elif selection_metric == "precision":
        values = precision
    else:
        raise ValueError("Threshold selection supports f2, f1, recall or precision.")
    thresholds = np.append(thresholds, np.nextafter(score.max(), np.inf))
    values = np.append(values, 0.0)
    best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])


class DamageProcedure(BaseEstimator):
    """Persistable fitted base pipeline, optional calibrator and fixed threshold."""

    def __init__(self, estimator, calibration="none", tune_threshold=True,
                 selection_metric="f2", seed=42, context="unspecified",
                 min_isotonic_events=1000, min_isotonic_class=50):
        self.estimator = estimator
        self.calibration = calibration
        self.tune_threshold = tune_threshold
        self.selection_metric = selection_metric
        self.seed = seed
        self.context = context
        self.min_isotonic_events = min_isotonic_events
        self.min_isotonic_class = min_isotonic_class

    def fit(self, X, y, groups, roles=None):
        _aligned_inputs(X, y, groups)
        if self.calibration not in {"none", "sigmoid", "isotonic"}:
            raise ValueError("calibration must be none, sigmoid or isotonic.")
        roles = (procedure_roles(X, y, groups, calibration=self.calibration,
                                 tune_threshold=self.tune_threshold, seed=self.seed)
                 if roles is None else roles.copy())
        validate_roles(roles, y, groups, calibration=self.calibration,
                       tune_threshold=self.tune_threshold)
        self.role_assignments_ = pd.DataFrame({"EPISODE_ID": groups,
                                              "procedure_role": roles})
        self.roles_ = roles.copy()
        self.training_event_ids_ = X.index.copy()
        self.base_training_event_ids_ = X.index[roles.eq("base")].copy()
        self.classes_ = np.array([0, 1], dtype=np.int8)
        self.base_estimator_ = clone(self.estimator)
        # Public alias used by Phase-3/4 audit and handover code.
        self.estimator_ = self.base_estimator_
        base = roles.eq("base")
        self.base_estimator_.fit(X.loc[base], y.loc[base].astype("int8"))
        self.calibrator_ = None
        if self.calibration != "none":
            calibration = roles.eq("calibration")
            calibration_y = y.loc[calibration].astype("int8")
            calibration_score = estimator_scores(self.base_estimator_, X.loc[calibration])["raw_score"]
            if self.calibration == "sigmoid":
                self.calibrator_ = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000,
                                                       random_state=self.seed)
                self.calibrator_.fit(calibration_score.reshape(-1, 1), calibration_y)
            else:
                if (len(calibration_y) < self.min_isotonic_events or
                        calibration_y.value_counts().min() < self.min_isotonic_class):
                    raise ValueError("Isotonic calibration requires at least "
                                     f"{self.min_isotonic_events} events and "
                                     f"{self.min_isotonic_class} per class in its reserved role.")
                self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                self.calibrator_.fit(calibration_score, calibration_y)
        # Frozen base/calibrator: no fit follows threshold learning.
        sample = self.score_bundle(X.iloc[:1])
        self.default_threshold_ = sample["default_threshold"]
        self.threshold_ = self.default_threshold_
        if self.tune_threshold:
            threshold = roles.eq("threshold")
            held_score = self.score_bundle(X.loc[threshold])["score"]
            self.threshold_ = choose_threshold(y.loc[threshold], held_score, self.selection_metric)
        self.fit_summary_ = {
            "context": self.context, "calibration": self.calibration,
            "calibration_guard": {"min_isotonic_events": self.min_isotonic_events,
                                  "min_isotonic_class": self.min_isotonic_class},
            "selection_metric": self.selection_metric,
            "threshold_rule": "score >= threshold; metric ties choose highest threshold",
            "default_threshold": self.default_threshold_, "learned_threshold": self.threshold_,
            "role_events": roles.value_counts().to_dict(),
            "role_episodes": self.role_assignments_.groupby("procedure_role").EPISODE_ID.nunique().to_dict(),
            "base_refitted_after_calibration": False,
        }
        return self

    def score_bundle(self, X):
        check_is_fitted(self, "base_estimator_")
        result = estimator_scores(self.base_estimator_, X)
        if self.calibrator_ is not None:
            values = result["raw_score"]
            if self.calibration == "sigmoid":
                positive = int(np.flatnonzero(self.calibrator_.classes_ == 1)[0])
                probability = self.calibrator_.predict_proba(values.reshape(-1, 1))[:, positive]
            else:
                probability = self.calibrator_.predict(values)
            result.update(score=np.asarray(probability), score_kind="probability",
                          probability=np.asarray(probability), default_threshold=0.5)
        return result

    def predict(self, X):
        check_is_fitted(self, "threshold_")
        return (self.score_bundle(X)["score"] >= self.threshold_).astype(np.int8)

    def predict_proba(self, X):
        probability = self.score_bundle(X)["probability"]
        if probability is None:
            raise AttributeError("Uncalibrated decision_function scores are not probabilities.")
        return np.column_stack((1 - probability, probability))


def fit_procedure(estimator, X, y, groups, *, calibration="none", tune_threshold=True,
                  selection_metric="f2", seed=42, context="unspecified", roles=None,
                  min_isotonic_events=1000, min_isotonic_class=50):
    """Fit a fresh procedure using roles reserved before hyperparameter tuning."""
    return DamageProcedure(estimator, calibration=calibration, tune_threshold=tune_threshold,
                           selection_metric=selection_metric, seed=seed, context=context,
                           min_isotonic_events=min_isotonic_events,
                           min_isotonic_class=min_isotonic_class).fit(X, y, groups, roles=roles)


def score_bundle(estimator, X):
    return estimator.score_bundle(X) if isinstance(estimator, DamageProcedure) else estimator_scores(estimator, X)


def evaluate_scores(y, bundle, threshold=None):
    """Metrics for class 1; AP is average precision, not trapezoidal PR-AUC.

    Precision/recall/F-scores and degenerate MCC use zero for undefined denominators. ROC-AUC and
    AP are NaN with an explicit warning when an evaluation slice has one class.
    Brier/log loss are absent (NaN) for uncalibrated margins.
    """
    y = np.asarray(y, dtype=int)
    score = np.asarray(bundle["score"], dtype=float)
    if len(y) != len(score) or not len(y) or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Known binary evaluation labels and aligned scores are required.")
    threshold = bundle["default_threshold"] if threshold is None else threshold
    thresholds = np.asarray(threshold, dtype=float)
    if thresholds.ndim > 1 or (thresholds.ndim == 1 and thresholds.shape != score.shape):
        raise ValueError("Threshold must be scalar or contain one frozen threshold per evaluation row.")
    if not np.isfinite(thresholds).all():
        raise ValueError("Evaluation thresholds must be finite.")
    row_specific = thresholds.ndim == 1
    prediction = (score >= thresholds).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    if not both:
        warnings.warn("Single-class evaluation slice: AP/ROC-AUC/Balanced Accuracy are undefined.", RuntimeWarning)
    probability = bundle["probability"]
    result = {
        "threshold": np.nan if row_specific else float(thresholds), "events": len(y),
        "precision_positive": float(precision_score(y, prediction, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y, prediction, pos_label=1, zero_division=0)),
        "f1_positive": float(f1_score(y, prediction, pos_label=1, zero_division=0)),
        "f2_positive": float(fbeta_score(y, prediction, beta=2, pos_label=1, zero_division=0)),
        "AP": float(average_precision_score(y, score)) if both else np.nan,
        "ROC_AUC": float(roc_auc_score(y, score)) if both else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)) if both else np.nan,
        "MCC": float(matthews_corrcoef(y, prediction)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "brier_score": float(brier_score_loss(y, probability)) if probability is not None else np.nan,
        "log_loss": float(log_loss(y, np.column_stack((1 - probability, probability)), labels=[0, 1]))
        if probability is not None else np.nan,
    }
    if row_specific:
        result["threshold_rule"] = "row_specific_frozen_outer_thresholds"
    return result


def calibration_bins(y, bundle, n_bins=10):
    """Diagnostic calibration points on evaluation rows only; never fit a calibrator."""
    probability = bundle["probability"]
    if probability is None:
        return pd.DataFrame(columns=["mean_predicted_probability", "observed_positive_fraction"])
    observed, predicted = calibration_curve(y, probability, n_bins=n_bins, strategy="uniform")
    return pd.DataFrame({"mean_predicted_probability": predicted,
                         "observed_positive_fraction": observed})
