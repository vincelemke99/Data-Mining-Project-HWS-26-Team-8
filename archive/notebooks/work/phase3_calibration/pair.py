"""A paired raw/isotonic procedure sharing exactly one frozen base pipeline.

Explicit episode-disjoint base, calibration and threshold roles are mandatory.
The calibration mapping is unweighted and sees only held-out class-1
probabilities. Both decision thresholds are learned on the same separate role.
Evaluation helpers never learn a mapping or reselect a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

from joblib import parallel_backend
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.utils.validation import check_is_fitted

from phase3_procedure import (
    _aligned_inputs, choose_threshold, estimator_scores, evaluate_scores, validate_roles,
)


VARIANTS = ("none", "isotonic")
RANKING_NOTE = (
    "Isotonic calibration is nondecreasing and may create probability ties; "
    "AP and ROC-AUC can change because of those ties. Evaluation labels never "
    "fit calibration or choose a threshold."
)


def _raw_probability_bundle(estimator, X):
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("The isotonic pair requires actual class-1 probabilities, not decision-function margins.")
    # RandomForest's concurrent tree accumulation can vary at machine roundoff.
    # A sequential joblib prediction backend fixes its summation order while
    # leaving the fitted model's training parameters/native thread caps intact.
    with parallel_backend("sequential"):
        bundle = estimator_scores(estimator, X)
    if bundle["probability"] is None or bundle["raw_score_kind"] != "probability":
        raise TypeError("The isotonic pair accepts probability-producing base classifiers only.")
    probability = np.asarray(bundle["probability"], dtype=float)
    if probability.ndim != 1 or len(probability) != len(X):
        raise ValueError("Base class-1 probability output must contain exactly one value per event.")
    return bundle


def _calibrated_bundle(raw_bundle, calibrator=None):
    raw = np.asarray(raw_bundle["probability"], dtype=float)
    probability = raw if calibrator is None else np.asarray(calibrator.predict(raw), dtype=float)
    if (probability.shape != raw.shape or not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()):
        raise ValueError("The fitted mapping returned invalid class-1 probabilities.")
    return {"raw_score": raw, "raw_score_kind": "probability",
            "score": probability, "score_kind": "probability",
            "probability": probability, "default_threshold": 0.5}


def _variant_name(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Variant must be one of {VARIANTS}.")
    return variant


def _decision_threshold(thresholdname, learned):
    if thresholdname == "standard":
        return 0.5
    if thresholdname == "training_selected":
        return float(learned)
    raise ValueError("thresholdname must be standard or training_selected.")


@dataclass(frozen=True)
class FrozenCalibrationVariant:
    """Read-only procedure view referencing the pair's same fitted base object."""

    base_estimator_: object
    calibrator_: object
    threshold_: float
    variant: str

    @property
    def classes_(self):
        # The view's predict_proba output is explicitly ordered [0, 1].
        return np.array([0, 1], dtype=np.int8)

    @property
    def default_threshold_(self):
        return 0.5

    def score_bundle(self, X):
        return _calibrated_bundle(_raw_probability_bundle(self.base_estimator_, X), self.calibrator_)

    def predict_proba(self, X):
        probability = self.score_bundle(X)["probability"]
        return np.column_stack((1 - probability, probability))

    def predict(self, X, thresholdname="training_selected"):
        threshold = _decision_threshold(thresholdname, self.threshold_)
        return (self.score_bundle(X)["probability"] >= threshold).astype(np.int8)


class FrozenCalibrationPair(BaseEstimator):
    """Fit one base, one isotonic mapping and two independent F2 thresholds.

    Full protocol guard defaults are 1,000 calibration events and 50 per class.
    Explicit technical smoke overrides may use 50 events and five per class;
    smaller guards are rejected. The fitted object cannot be refitted: clone or
    construct a new pair for a different training context.
    """

    def __init__(self, estimator, min_calibration_events=1000, min_calibration_class=50):
        self.estimator = estimator
        self.min_calibration_events = min_calibration_events
        self.min_calibration_class = min_calibration_class

    def fit(self, X, y, groups, roles):
        if hasattr(self, "base_estimator_"):
            raise RuntimeError("This frozen pair is already fitted. Clone or construct a new pair instead of refitting.")
        started = time.perf_counter()
        _aligned_inputs(X, y, groups)
        if not X.columns.is_unique:
            raise ValueError("Pair inputs need unique feature columns.")
        validate_roles(roles, y, groups, calibration="isotonic", tune_threshold=True)
        for value, minimum, name in ((self.min_calibration_events, 50, "min_calibration_events"),
                                     (self.min_calibration_class, 5, "min_calibration_class")):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}; full defaults are 1000 events/50 per class.")
        calibration = roles.eq("calibration")
        calibration_y = y.loc[calibration].astype("int8")
        calibration_counts = calibration_y.value_counts().sort_index()
        if (len(calibration_y) < self.min_calibration_events or
                calibration_counts.min() < self.min_calibration_class):
            raise ValueError(
                "Isotonic calibration support is below the declared guard: "
                f"{len(calibration_y)} events, class counts {calibration_counts.to_dict()}; "
                f"required {self.min_calibration_events} events and {self.min_calibration_class} per class."
            )
        if not hasattr(self.estimator, "predict_proba"):
            raise TypeError("The isotonic pair requires a probability-producing base estimator.")
        self.roles_ = roles.copy()
        self.role_assignments_ = pd.DataFrame({"EPISODE_ID": groups, "procedure_role": roles})
        self.training_event_ids_ = X.index.copy()
        self.base_training_event_ids_ = X.index[roles.eq("base")].copy()
        self.calibration_event_ids_ = X.index[calibration].copy()
        self.threshold_event_ids_ = X.index[roles.eq("threshold")].copy()
        self.classes_ = np.array([0, 1], dtype=np.int8)
        self.base_estimator_ = clone(self.estimator)
        base_start = time.perf_counter()
        self.base_estimator_.fit(X.loc[roles.eq("base")], y.loc[roles.eq("base")].astype("int8"))
        base_seconds = time.perf_counter() - base_start
        prediction_start = time.perf_counter()
        calibration_raw = _raw_probability_bundle(self.base_estimator_, X.loc[calibration])
        calibration_prediction_seconds = time.perf_counter() - prediction_start
        self.calibrator_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibration_start = time.perf_counter()
        # Deliberately no sample_weight: this estimates the observed damage
        # frequency in calibration episodes, independent of classifier weights.
        self.calibrator_.fit(calibration_raw["probability"], calibration_y)
        isotonic_seconds = time.perf_counter() - calibration_start
        threshold = roles.eq("threshold")
        prediction_start = time.perf_counter()
        threshold_raw = _raw_probability_bundle(self.base_estimator_, X.loc[threshold])
        threshold_prediction_seconds = time.perf_counter() - prediction_start
        threshold_bundles = {"none": _calibrated_bundle(threshold_raw),
                             "isotonic": _calibrated_bundle(threshold_raw, self.calibrator_)}
        self.thresholds_, threshold_seconds = {}, {}
        for variant, bundle in threshold_bundles.items():
            selection_start = time.perf_counter()
            self.thresholds_[variant] = choose_threshold(y.loc[threshold], bundle["probability"], selection_metric="f2")
            threshold_seconds[variant] = time.perf_counter() - selection_start
        # These are views; no clone, model fit, preprocessing fit or calibrator
        # fit occurs after either threshold is selected.
        self.variants_ = {
            "none": FrozenCalibrationVariant(self.base_estimator_, None, self.thresholds_["none"], "none"),
            "isotonic": FrozenCalibrationVariant(self.base_estimator_, self.calibrator_,
                                                 self.thresholds_["isotonic"], "isotonic"),
        }
        self.default_threshold_ = 0.5
        self.fit_summary_ = {
            "base_fit_count": 1, "isotonic_fit_count": 1,
            "fit_counts": {"base": 1, "isotonic": 1},
            "base_fit_seconds": base_seconds, "isotonic_fit_seconds": isotonic_seconds,
            "calibration_prediction_seconds": calibration_prediction_seconds,
            "threshold_prediction_seconds": threshold_prediction_seconds,
            "threshold_selection_seconds_none": threshold_seconds["none"],
            "threshold_selection_seconds_isotonic": threshold_seconds["isotonic"],
            "total_fit_seconds": time.perf_counter() - started,
            "selection_metric": "f2", "positive_class": 1,
            "threshold_rule": "probability >= threshold; F2 ties choose highest threshold",
            "standard_threshold": 0.5, "thresholds": self.thresholds_.copy(),
            "role_events": {str(k): int(v) for k, v in roles.value_counts().items()},
            "role_episodes": {str(k): int(v) for k, v in self.role_assignments_.groupby("procedure_role").EPISODE_ID.nunique().items()},
            "role_class_counts": {role: {int(k): int(v) for k, v in y.loc[roles.eq(role)].value_counts().sort_index().items()}
                                  for role in ("base", "calibration", "threshold")},
            "calibration_guard": {"min_events": int(self.min_calibration_events),
                                  "min_class": int(self.min_calibration_class)},
            "technical_smoke_guard": bool(self.min_calibration_events < 1000 or self.min_calibration_class < 50),
            "isotonic_unweighted": True, "isotonic_sample_weight_used": False,
            "base_refitted_after_calibration": False, "shared_base_identity": True,
            "prediction_backend_policy": "joblib sequential for deterministic forest accumulation; native model thread parameters unchanged",
            "raw_calibration_unique_probabilities": int(np.unique(calibration_raw["probability"]).size),
        }
        return self

    def score_variants(self, X):
        check_is_fitted(self, "variants_")
        raw = _raw_probability_bundle(self.base_estimator_, X)
        return {"none": _calibrated_bundle(raw), "isotonic": _calibrated_bundle(raw, self.calibrator_)}

    def predict(self, X, variant, thresholdname="training_selected"):
        variant = _variant_name(variant)
        check_is_fitted(self, "thresholds_")
        threshold = _decision_threshold(thresholdname, self.thresholds_[variant])
        return (self.score_variants(X)[variant]["probability"] >= threshold).astype(np.int8)

    def predict_proba(self, X, variant):
        probability = self.score_variants(X)[_variant_name(variant)]["probability"]
        return np.column_stack((1 - probability, probability))


def fit_isotonic_pair(template, X, y, groups, roles, *,
                      min_calibration_events=1000, min_calibration_class=50):
    """Create a fresh pair; all supplied records must be current training roles."""
    return FrozenCalibrationPair(template, min_calibration_events=min_calibration_events,
                                 min_calibration_class=min_calibration_class).fit(X, y, groups, roles)


def _diagnostic_inputs(y, probability, bins):
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    if isinstance(y, pd.Series) and isinstance(probability, pd.Series) and not y.index.equals(probability.index):
        raise ValueError("Diagnostic labels and probabilities must have identical EVENT_ID alignment.")
    values, probability = np.asarray(y), np.asarray(probability, dtype=float)
    if (values.ndim != 1 or probability.ndim != 1 or len(values) != len(probability)
            or pd.isna(values).any() or not set(np.unique(values)).issubset({0, 1})):
        raise ValueError("Diagnostic inputs require aligned known binary labels and one-dimensional probabilities.")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Diagnostic probabilities must be finite and between zero and one.")
    # Uniform [lower, upper) bins; endpoint 1 is explicitly in the last bin.
    membership = np.minimum((probability * bins).astype(np.int64), bins - 1)
    return values.astype(np.int8), probability, int(bins), membership


def calibration_table(y, probability, bins=10):
    """Uniform reliability bins including empty bins and exact endpoints 0/1."""
    y, probability, bins, membership = _diagnostic_inputs(y, probability, bins)
    counts = np.bincount(membership, minlength=bins)
    positives = np.bincount(membership, weights=y, minlength=bins).astype(np.int64)
    sums = np.bincount(membership, weights=probability, minlength=bins)
    mean = np.divide(sums, counts, out=np.full(bins, np.nan), where=counts > 0)
    observed = np.divide(positives, counts, out=np.full(bins, np.nan), where=counts > 0)
    return pd.DataFrame({"bin": np.arange(bins), "bin_lower": np.arange(bins) / bins,
                         "bin_upper": np.arange(1, bins + 1) / bins,
                         "count": counts, "positives": positives, "negatives": counts - positives,
                         "mean_predicted_probability": mean, "observed_positive_fraction": observed,
                         "empty_bin": counts == 0})


def probability_histogram(y, probability, bins=20):
    """Uniform class-specific probability counts and exact-tie diagnostics."""
    y, probability, bins, membership = _diagnostic_inputs(y, probability, bins)
    zero = np.bincount(membership[y == 0], minlength=bins)
    positive = np.bincount(membership[y == 1], minlength=bins)
    unique, multiplicity = np.unique(probability, return_counts=True)
    unique_bins = np.minimum((unique * bins).astype(np.int64), bins - 1)
    tied = multiplicity > 1
    return pd.DataFrame({
        "bin": np.arange(bins), "bin_lower": np.arange(bins) / bins,
        "bin_upper": np.arange(1, bins + 1) / bins,
        "count": zero + positive, "class_0_count": zero, "class_1_count": positive,
        "unique_probabilities": np.bincount(unique_bins, minlength=bins),
        "tied_probability_values": np.bincount(unique_bins[tied], minlength=bins),
        "tied_events": np.bincount(unique_bins[tied], weights=multiplicity[tied], minlength=bins).astype(np.int64),
        "tie_excess_events": np.bincount(unique_bins, weights=multiplicity - 1, minlength=bins).astype(np.int64),
    })


def _tie_summary(probability):
    unique, counts = np.unique(probability, return_counts=True)
    return {"unique_probability_count": int(unique.size),
            "tied_probability_values": int((counts > 1).sum()),
            "tied_events": int(counts[counts > 1].sum()),
            "tie_excess_events": int((counts - 1).sum()),
            "probability_at_zero_count": int((probability == 0).sum()),
            "probability_at_one_count": int((probability == 1).sum())}


def evaluate_pair(pair, X, y, *, calibration_bins=10, histogram_bins=20):
    """Return frozen-threshold metrics, reliability bins and distributions.

    The four metric rows are none/isotonic × standard/training_selected. The
    same independent evaluation labels serve only reporting; no statistic in
    these returned tables modifies a fitted procedure.
    """
    if not isinstance(y, pd.Series) or not y.index.equals(X.index):
        raise ValueError("Pair evaluation labels must have exactly the EVENT_ID index/order of X.")
    bundles = pair.score_variants(X)
    metrics, curves, distributions = [], [], []
    for variant in VARIANTS:
        bundle = bundles[variant]
        _diagnostic_inputs(y, bundle["probability"], calibration_bins)
        ties = _tie_summary(bundle["probability"])
        for name in ("standard", "training_selected"):
            threshold = _decision_threshold(name, pair.thresholds_[variant])
            metrics.append({"calibration": variant, "threshold_name": name,
                            **evaluate_scores(y, bundle, threshold), **ties,
                            "ranking_note": RANKING_NOTE})
        curves.append(calibration_table(y, bundle["probability"], bins=calibration_bins).assign(calibration=variant))
        distributions.append(probability_histogram(y, bundle["probability"], bins=histogram_bins).assign(calibration=variant))
    return pd.DataFrame(metrics), pd.concat(curves, ignore_index=True), pd.concat(distributions, ignore_index=True)
