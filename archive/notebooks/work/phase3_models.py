"""Cloneable Phase-3 baselines, Phase-2 pipeline factories and bounded searches.

The Phase-2 feature definitions and measured-wind algorithm are imported, never
modified. Every estimator receives a fresh preprocessing pipeline at every fit.
"""
from __future__ import annotations

import importlib.metadata

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from phase2_features import WIND_METADATA_COLUMNS, feature_columns
from phase2_preprocessing import make_preprocessor


BASELINES = ("dummy", "always_positive", "event_type")
MODEL_NAMES = ("decision_tree", "linear_svc", "random_forest", "xgboost")
EXTENSION_MODEL_NAMES = ("catboost", "lightgbm", "logistic", "logistic_poly2")
ABLATIONS = {
    "C_no_magnitude_type": ("MAGNITUDE_TYPE",),
    "C_no_source": ("SOURCE",),
    "C_no_tornado_geometry": ("TOR_LENGTH", "TOR_WIDTH"),
    "C_no_spatial": (
        "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON",
        "ENDPOINT_DISPLACEMENT_KM", "COORDS_MISSING",
    ),
}
XGBOOST_SPARSE_POLICY = {
    "input": "CSR float32 from Phase-2 SparseColumnTransformer for both fit and prediction",
    "missing": "np.nan; never missing=0",
    "implicit_zero": "Phase 2 eliminates explicit zeros: absent CSR entries follow XGBoost's learned missing branch",
    "consequence": "zero numerical values and absent one-hot levels share sparse absence semantics within each column; this differs from dense zero semantics",
    "consistency": "no dense conversion or representation change between training and inference",
    "early_stopping": False,
}


def model_feature_columns(set_name, variant="base"):
    """Explicit Phase-3 allowlist; ablation declarations never mutate Phase 2."""
    columns = feature_columns(set_name)
    if variant == "base":
        return columns
    if set_name != "C" or variant not in ABLATIONS:
        raise ValueError(f"Unknown/incompatible feature variant: {set_name}/{variant}")
    excluded = set(ABLATIONS[variant])
    if not excluded.issubset(columns):
        raise ValueError("Ablation contract no longer agrees with Phase-2 features.")
    return [column for column in columns if column not in excluded]


class FeatureAllowlist(TransformerMixin, BaseEstimator):
    """Select declared columns, preserving EVENT_ID and pandas dtypes."""

    def __init__(self, columns):
        self.columns = columns

    def _validated(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise TypeError("Phase-3 pipeline requires a DataFrame with unique columns.")
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise ValueError(f"Missing Phase-3 pipeline columns: {sorted(missing)}")
        return X

    def fit(self, X, y=None):
        self._validated(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        return self._validated(X).loc[:, list(self.columns)].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(self.columns, dtype=object)


def make_variant_preprocessor(set_name, variant="base", scaled=False,
                              training_context="unspecified"):
    """Adapt a fresh Phase-2 factory's explicit selectors for an ablation.

    All preprocessing algorithms remain the Phase-2 implementations. Removing
    columns here removes their value channels and any generated indicators.
    """
    allowed = set(model_feature_columns(set_name, variant))
    preprocessor = make_preprocessor(set_name, scaled=scaled,
                                    training_context=training_context)
    if variant != "base":
        column_transformer = preprocessor.named_steps["columns"]
        transformers = []
        for name, transformer, columns in column_transformer.transformers:
            selected = [column for column in columns if column in allowed]
            if selected:
                transformers.append((name, transformer, selected))
        column_transformer.set_params(transformers=transformers)
    return preprocessor


class EventTypeRateClassifier(ClassifierMixin, BaseEstimator):
    """Training-only empirical positive rate by EVENT_TYPE.

    No smoothing is estimated. An unseen/missing type uses the overall rate of
    the actual training partition. Missing is a distinct categorical token.
    """

    def __init__(self):
        pass

    @staticmethod
    def _types(X):
        if not isinstance(X, pd.DataFrame) or X.columns.tolist() != ["EVENT_TYPE"]:
            raise ValueError("EventTypeRateClassifier accepts EVENT_TYPE only.")
        return X["EVENT_TYPE"].astype("string").fillna("__MISSING_EVENT_TYPE__")

    def fit(self, X, y):
        types = self._types(X)
        values = np.asarray(y, dtype=np.int8)
        if len(types) != len(values) or set(np.unique(values)) != {0, 1}:
            raise ValueError("EVENT_TYPE baseline training requires aligned binary classes 0 and 1.")
        frame = pd.DataFrame({"type": types.to_numpy(), "y": values})
        self.rates_ = frame.groupby("type", sort=True)["y"].mean().to_dict()
        self.support_ = frame.groupby("type", sort=True).size().to_dict()
        self.fallback_rate_ = float(values.mean())
        self.classes_ = np.array([0, 1], dtype=np.int8)
        self.n_features_in_ = 1
        self.feature_names_in_ = np.array(["EVENT_TYPE"], dtype=object)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "rates_")
        positive = self._types(X).map(self.rates_).fillna(self.fallback_rate_).to_numpy(dtype=float)
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int8)


def check_xgboost():
    """Fail explicitly when the required candidate cannot be imported."""
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as error:
        raise ImportError(
            "Phase 3 requires XGBoost; it is never substituted or skipped. "
            "Install a compatible xgboost package in the active ie500 environment "
            "with a targeted installation (no blanket package upgrades). "
            f"Original import error: {error}"
        ) from error
    return {"version": importlib.metadata.version("xgboost"),
            "estimator": XGBClassifier.__name__, "sparse_policy": XGBOOST_SPARSE_POLICY}


class FitLocalXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBClassifier adapter whose positive weight is learned in each fit.

    sklearn's clone/search interfaces expose only weight_mode, not a globally
    precomputed ratio. Every fit gets fresh trees and actual local labels.
    """

    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=4,
                 min_child_weight=1, subsample=1.0, colsample_bytree=1.0,
                 reg_alpha=0.0, reg_lambda=1.0, weight_mode=None,
                 random_state=42, n_jobs=1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.weight_mode = weight_mode
        self.random_state = random_state
        self.n_jobs = n_jobs

    @staticmethod
    def _matrix(X):
        if not sparse.isspmatrix_csr(X) or X.dtype != np.float32:
            raise TypeError("XGBoost requires the consistent Phase-2 CSR float32 representation.")
        if not np.isfinite(X.data).all():
            raise ValueError("Phase-2 imputation must produce finite stored CSR values.")
        # Canonicalize an explicitly stored zero too: inference may never turn a
        # training-time sparse absence into a dense numerical zero by accident.
        if np.any(X.data == 0):
            X = X.copy()
            X.eliminate_zeros()
        return X

    def fit(self, X, y):
        check_xgboost()
        from xgboost import XGBClassifier
        X = self._matrix(X)
        values = np.asarray(y, dtype=np.int8)
        if len(values) != X.shape[0] or set(np.unique(values)) != {0, 1}:
            raise ValueError("XGBoost requires aligned training labels containing both binary classes.")
        if self.weight_mode not in (None, "balanced"):
            raise ValueError("weight_mode must be None or 'balanced'.")
        self.class_counts_ = {int(c): int((values == c).sum()) for c in (0, 1)}
        self.scale_pos_weight_ = (self.class_counts_[0] / self.class_counts_[1]
                                  if self.weight_mode == "balanced" else 1.0)
        parameters = self.get_params(deep=False).copy()
        parameters.pop("weight_mode")
        self.estimator_ = XGBClassifier(
            **parameters, scale_pos_weight=self.scale_pos_weight_,
            objective="binary:logistic", tree_method="hist", eval_metric="logloss",
            missing=np.nan, verbosity=0,
        )
        self.estimator_.fit(X, values)
        self.classes_ = self.estimator_.classes_.copy()
        self.n_features_in_ = X.shape[1]
        self.sparse_policy_ = XGBOOST_SPARSE_POLICY.copy()
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._matrix(X))

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(self._matrix(X))


def make_pipeline(model_name, set_name, variant="base", seed=42,
                  training_context="unspecified", estimator_jobs=1):
    """Fresh, cloneable full input-selection -> preprocessing -> classifier."""
    if model_name in EXTENSION_MODEL_NAMES:
        from phase3_extensions import make_extension_pipeline
        return make_extension_pipeline(model_name, set_name, variant, seed,
                                       training_context, estimator_jobs)
    model_feature_columns(set_name, variant)  # validate even for baselines
    if model_name in BASELINES:
        if variant != "base":
            raise ValueError("Feature ablations do not apply to fixed baselines.")
        models = {
            "dummy": DummyClassifier(strategy="most_frequent", random_state=seed),
            "always_positive": DummyClassifier(strategy="constant", constant=1, random_state=seed),
            "event_type": EventTypeRateClassifier(),
        }
        return Pipeline([("select", FeatureAllowlist(["EVENT_TYPE"])),
                         ("model", models[model_name])])
    if model_name == "decision_tree":
        model = DecisionTreeClassifier(random_state=seed)
    elif model_name == "linear_svc":
        model = LinearSVC(C=1.0, class_weight=None, dual="auto", max_iter=20000,
                          tol=1e-4, random_state=seed)
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=200, random_state=seed,
                                       n_jobs=estimator_jobs)
    elif model_name == "xgboost":
        check_xgboost()
        model = FitLocalXGBClassifier(random_state=seed, n_jobs=estimator_jobs)
    else:
        raise ValueError(f"Unknown Phase-3 model: {model_name}")
    columns = model_feature_columns(set_name, variant)
    if set_name != "A":
        columns += list(WIND_METADATA_COLUMNS)
    return Pipeline([
        ("select", FeatureAllowlist(columns)),
        ("preprocess", make_variant_preprocessor(
            set_name, variant, scaled=model_name == "linear_svc",
            training_context=training_context)),
        ("model", model),
    ])


def search_space(model_name, smoke=False):
    """Finite bounded spaces for RandomizedSearchCV; all keys are model__*."""
    if model_name in EXTENSION_MODEL_NAMES:
        from phase3_extensions import extension_search_space
        return extension_search_space(model_name, smoke=smoke)
    if model_name in BASELINES:
        return {}
    if smoke:
        spaces = {
            "decision_tree": {"max_depth": [3], "min_samples_leaf": [2],
                              "criterion": ["gini"], "class_weight": [None, "balanced"]},
            "linear_svc": {"C": [0.1], "class_weight": [None, "balanced"]},
            "random_forest": {"n_estimators": [8], "max_depth": [4],
                              "min_samples_leaf": [2], "max_features": ["sqrt"],
                              "class_weight": [None, "balanced"]},
            "xgboost": {"n_estimators": [8], "learning_rate": [0.1],
                        "max_depth": [2], "min_child_weight": [1],
                        "subsample": [1.0], "colsample_bytree": [1.0],
                        "reg_alpha": [0.0], "reg_lambda": [1.0], "weight_mode": [None, "balanced"]},
        }
    else:
        spaces = {
            "decision_tree": {"max_depth": [4, 8, 12, 20, None],
                              "min_samples_leaf": [5, 20, 50, 100],
                              "criterion": ["gini", "entropy", "log_loss"],
                              "class_weight": [None, "balanced"]},
            "linear_svc": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                           "class_weight": [None, "balanced"]},
            "random_forest": {"n_estimators": [150, 300, 500],
                              "max_depth": [10, 20, None],
                              "min_samples_leaf": [1, 5, 20, 50],
                              "max_features": ["sqrt", "log2", 0.5],
                              "class_weight": [None, "balanced"]},
            "xgboost": {"n_estimators": [150, 300, 500],
                        "learning_rate": [0.03, 0.07, 0.15],
                        "max_depth": [3, 5, 7], "min_child_weight": [1, 5, 20],
                        "subsample": [0.7, 0.9, 1.0],
                        "colsample_bytree": [0.7, 0.9, 1.0],
                        "reg_alpha": [0.0, 0.1, 1.0],
                        "reg_lambda": [1.0, 5.0, 20.0],
                        "weight_mode": [None, "balanced"]},
        }
    if model_name not in spaces:
        raise ValueError(f"Unknown search model: {model_name}")
    return {"model__" + name: values for name, values in spaces[model_name].items()}
