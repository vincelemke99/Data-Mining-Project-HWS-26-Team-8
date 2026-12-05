"""Optional Phase-3 candidates with fit-local preprocessing and class weights.

The original four-model benchmark remains importable. These explicitly named
extensions reuse the Phase-2 measured-wind and numeric preprocessing algorithms.
CatBoost receives native categorical strings; no archive-wide vocabulary or
target encoding is fitted. All other extensions retain sparse one-hot inputs.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from phase2_features import FEATURE_SETS, WIND_METADATA_COLUMNS
from phase2_preprocessing import CATEGORICAL_MISSING_TOKEN, SparseColumnTransformer
from phase3_models import FeatureAllowlist, make_variant_preprocessor, model_feature_columns


EXTENSION_MODELS = ("catboost", "lightgbm", "logistic", "logistic_poly2")
POLYNOMIAL_CONTINUOUS_COLUMNS = (
    "START_HOUR", "TOTAL_INJURIES", "TOTAL_DEATHS", "DURATION_H", "END_HOUR",
    "HAIL_IN", "WIND_KT", "TOR_LENGTH", "TOR_WIDTH", "BEGIN_LAT", "BEGIN_LON",
    "END_LAT", "END_LON", "ENDPOINT_DISPLACEMENT_KM",
)
EXTENSION_REPRESENTATIONS = {
    "catboost": {
        "representation": "DataFrame: native categorical strings plus Phase-2 imputed numeric values/indicators",
        "category_missing": CATEGORICAL_MISSING_TOKEN,
        "encoding": "CatBoost training-only native categorical processing; max_ctr_complexity=1",
        "zero": "Numeric zero remains zero; only the small numeric block is materialized densely",
        "ram_limit": "used_ram_limit=2gb is advisory for CatBoost CPU categorical statistics, not a process memory cap",
    },
    "lightgbm": {
        "representation": "unscaled Phase-2 CSR float32",
        "zero_as_missing": False,
        "zero": "Implicit sparse zeros are numerical zero, consistently in fit/predict",
    },
    "logistic": {"representation": "scaled Phase-2 CSR float32", "penalty": "L2"},
    "logistic_poly2": {
        "representation": "scaled Phase-2 CSR float32 plus variance-scaled quadratic numeric terms",
        "polynomial": "PolynomialFeatures(degree=2, include_bias=False); append degree-2 terms only because original linear terms are already present",
        "continuous_allowlist": list(POLYNOMIAL_CONTINUOUS_COLUMNS),
        "maximum_added_terms": 105,
        "excluded": "all categorical channels, binary indicators, YEAR, MONTH, WEEKDAY",
    },
}


def check_extension_dependencies(models=EXTENSION_MODELS):
    """Import required optional packages explicitly; never replace a candidate."""
    unknown = set(models) - set(EXTENSION_MODELS)
    if unknown:
        raise ValueError(f"Unknown extension models: {sorted(unknown)}")
    packages = {"numpy", "pandas", "scipy", "scikit-learn"}
    for name in ("catboost", "lightgbm"):
        if name in models:
            try:
                importlib.import_module(name)
            except (ImportError, OSError) as error:
                raise ImportError(
                    f"The explicitly requested {name} candidate is unavailable: {error}. "
                    f"Install {name} in the active ie500 interpreter with a targeted "
                    "installation; no candidate is silently skipped or replaced."
                ) from error
            packages.add(name)
    return {"versions": {p: importlib.metadata.version(p) for p in sorted(packages)},
            "representations": {m: EXTENSION_REPRESENTATIONS[m] for m in models}}


def _name_digest(names):
    return hashlib.sha256(json.dumps(list(map(str, names)), ensure_ascii=True).encode()).hexdigest()


def _sparse_audit(matrix, names):
    if not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float32:
        raise TypeError("Extension preprocessing must preserve CSR float32.")
    finite = bool(np.isfinite(matrix.data).all())
    if not finite or matrix.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Nonfinite or inconsistent extension feature matrix/names.")
    if any(helper in str(name) for name in names for helper in WIND_METADATA_COLUMNS):
        raise ValueError("Wind processing helpers leaked into extension model features.")
    return {"representation": "CSR float32", "rows": int(matrix.shape[0]),
            "columns": int(matrix.shape[1]), "nnz": int(matrix.nnz),
            "matrix_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
            "all_finite": finite, "feature_names_sha256": _name_digest(names)}


class AuditedSparseColumns(TransformerMixin, BaseEstimator):
    """Wrap the existing Phase-2 column transformer; optionally add quadratics.

    PolynomialFeatures sees only at most fourteen already imputed/scaled numeric
    channels. The full categorical one-hot matrix is never expanded or densified.
    Linear channels are identical to the non-polynomial logistic pipeline.
    """

    def __init__(self, transformer, continuous_columns=(), quadratic=False):
        self.transformer = transformer
        self.continuous_columns = continuous_columns
        self.quadratic = quadratic

    def _assemble(self, matrix, fitting):
        matrix = sparse.csr_matrix(matrix, dtype=np.float32)
        if self.quadratic:
            numeric = matrix[:, self.continuous_positions_]
            if fitting:
                self.polynomial_ = PolynomialFeatures(degree=2, include_bias=False)
                expanded = self.polynomial_.fit_transform(numeric)
                self.quadratic_positions_ = np.flatnonzero(self.polynomial_.powers_.sum(axis=1) == 2)
                full_names = self.polynomial_.get_feature_names_out(self.continuous_columns)
                self.quadratic_names_ = ["quadratic__" + str(full_names[i]) for i in self.quadratic_positions_]
                self.quadratic_scaler_ = StandardScaler(with_mean=False)
                extra = self.quadratic_scaler_.fit_transform(expanded[:, self.quadratic_positions_])
            else:
                expanded = self.polynomial_.transform(numeric)
                extra = self.quadratic_scaler_.transform(expanded[:, self.quadratic_positions_])
            matrix = sparse.hstack([matrix, extra], format="csr", dtype=np.float32)
        matrix.eliminate_zeros()
        return matrix

    def _fit_transform(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.transformer_ = clone(self.transformer)
        matrix = self.transformer_.fit_transform(X, y)
        self.linear_names_ = list(self.transformer_.get_feature_names_out())
        self.quadratic_names_ = []
        if self.quadratic:
            if (len(set(self.continuous_columns)) != len(self.continuous_columns) or
                    not set(self.continuous_columns).issubset(POLYNOMIAL_CONTINUOUS_COLUMNS)):
                raise ValueError("Polynomial expansion is restricted to the declared continuous numeric block.")
            expected = ["numeric__" + c for c in self.continuous_columns]
            if not expected or not set(expected).issubset(self.linear_names_):
                raise ValueError("Polynomial continuous allowlist does not match actual numeric channels.")
            self.continuous_positions_ = np.array([self.linear_names_.index(n) for n in expected])
        result = self._assemble(matrix, fitting=True)
        self.output_names_ = np.asarray(self.linear_names_ + self.quadratic_names_, dtype=object)
        self.audit_ = _sparse_audit(result, self.output_names_)
        self.audit_.update(polynomial_degree=2 if self.quadratic else None,
                           polynomial_include_bias=False if self.quadratic else None,
                           continuous_columns=list(self.continuous_columns) if self.quadratic else [],
                           added_quadratic_terms=len(self.quadratic_names_))
        return result

    def fit(self, X, y=None):
        self._fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        if fit_params:
            raise TypeError("Unsupported extension preprocessing fit parameters.")
        return self._fit_transform(X, y)

    def transform(self, X):
        check_is_fitted(self, "output_names_")
        if list(X.columns) != self.feature_names_in_.tolist():
            raise ValueError("Extension feature column/order differs from training.")
        result = self._assemble(self.transformer_.transform(X), fitting=False)
        self.last_transform_audit_ = _sparse_audit(result, self.output_names_)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_names_")
        return self.output_names_.copy()


class NativeCategoricalColumns(TransformerMixin, BaseEstimator):
    """Native strings and the existing Phase-2 numeric/indicator pipelines.

    Only the bounded numeric block is converted to a dense DataFrame. No fitted
    one-hot vocabulary, label encoder, or global target statistic is involved.
    """

    def __init__(self, set_name, variant="base"):
        self.set_name = set_name
        self.variant = variant

    def _categories(self, X):
        return X.loc[:, self.categorical_columns_].astype("string").fillna(
            CATEGORICAL_MISSING_TOKEN).astype(object)

    def _assemble(self, X, numeric):
        numeric = sparse.csr_matrix(numeric, dtype=np.float32)
        if not np.isfinite(numeric.data).all():
            raise ValueError("CatBoost numeric channels must be finite after Phase-2 imputation.")
        frame = pd.concat([
            self._categories(X),
            pd.DataFrame(numeric.toarray(), index=X.index, columns=self.numeric_names_),
        ], axis=1)
        if frame.columns.tolist() != self.output_names_.tolist() or not frame.columns.is_unique:
            raise ValueError("Native categorical feature names/width changed.")
        audit = {"representation": "native-category DataFrame", "rows": len(frame),
                 "columns": frame.shape[1], "categorical_columns": self.categorical_columns_,
                 "numeric_columns": len(self.numeric_names_), "numeric_all_finite": True,
                 "all_finite": True, "categorical_all_complete_strings": True,
                 "dataframe_bytes_deep": int(frame.memory_usage(index=True, deep=True).sum()),
                 "feature_names_sha256": _name_digest(frame.columns)}
        return frame, audit

    def _fit_transform(self, X, y):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        allowed = set(model_feature_columns(self.set_name, self.variant))
        self.categorical_columns_ = [c for c in FEATURE_SETS[self.set_name]["categorical"] if c in allowed]
        reference = make_variant_preprocessor(self.set_name, self.variant, scaled=False)
        numeric_transformers = [(name, clone(transformer), list(columns))
                                for name, transformer, columns in reference.named_steps["columns"].transformers
                                if name != "categorical"]
        self.numeric_transformer_ = SparseColumnTransformer(
            transformers=numeric_transformers, remainder="drop", sparse_threshold=1.0,
            n_jobs=1, verbose_feature_names_out=True)
        numeric = self.numeric_transformer_.fit_transform(X, y)
        self.numeric_names_ = list(self.numeric_transformer_.get_feature_names_out())
        self.output_names_ = np.asarray(self.categorical_columns_ + self.numeric_names_, dtype=object)
        if any(helper in name for name in self.output_names_ for helper in WIND_METADATA_COLUMNS):
            raise ValueError("Wind helper leaked into native model columns.")
        frame, self.audit_ = self._assemble(X, numeric)
        return frame

    def fit(self, X, y=None):
        self._fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        if fit_params:
            raise TypeError("Unsupported native preprocessing fit parameters.")
        return self._fit_transform(X, y)

    def transform(self, X):
        check_is_fitted(self, "output_names_")
        if list(X.columns) != self.feature_names_in_.tolist():
            raise ValueError("Native categorical input columns/order differ from training.")
        frame, self.last_transform_audit_ = self._assemble(X, self.numeric_transformer_.transform(X))
        return frame

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_names_")
        return self.output_names_.copy()


class _FitLocalClassifier(ClassifierMixin, BaseEstimator):
    def _training_labels(self, X, y):
        values = np.asarray(y)
        if len(values) != X.shape[0] or set(np.unique(values)) != {0, 1}:
            raise ValueError("Actual training labels must contain aligned binary classes 0 and 1.")
        if self.weight_mode not in (None, "balanced"):
            raise ValueError("weight_mode must be None or 'balanced'.")
        self.class_counts_ = {c: int((values == c).sum()) for c in (0, 1)}
        self.effective_class_weights_ = {
            c: len(values) / (2 * self.class_counts_[c]) if self.weight_mode == "balanced" else 1.0
            for c in (0, 1)}
        return values.astype(np.int8)

    def _finish_fit(self, X):
        self.classes_ = np.asarray(self.estimator_.classes_, dtype=np.int8)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self._prediction_input(X))

    def predict(self, X):
        check_is_fitted(self, "classes_")
        positive = int(np.flatnonzero(self.classes_ == 1)[0])
        return (self.predict_proba(X)[:, positive] >= 0.5).astype(np.int8)


def _finite_csr(X):
    if not sparse.isspmatrix_csr(X) or X.dtype != np.float32:
        raise TypeError("Sparse extension models require the fitted CSR float32 representation.")
    if not np.isfinite(X.data).all():
        raise ValueError("Nonfinite stored CSR values after preprocessing.")
    return X


class FitLocalLogisticClassifier(_FitLocalClassifier):
    """L2 logistic regression; weights use only this exact fit's labels."""

    def __init__(self, C=1.0, weight_mode=None, max_iter=2000, tol=1e-4,
                 random_state=42, n_jobs=1):
        self.C = C
        self.weight_mode = weight_mode
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prediction_input(self, X):
        return _finite_csr(X)

    def fit(self, X, y):
        X = _finite_csr(X)
        values = self._training_labels(X, y)
        self.estimator_ = LogisticRegression(
            C=self.C, class_weight=self.effective_class_weights_ if self.weight_mode else None,
            solver="liblinear", max_iter=self.max_iter, tol=self.tol, random_state=self.random_state)
        with threadpool_limits(limits=self.n_jobs):
            self.estimator_.fit(X, values)
        return self._finish_fit(X)


class FitLocalLGBMClassifier(_FitLocalClassifier):
    """Sparse LightGBM; implicit zero remains zero (zero_as_missing=False)."""

    def __init__(self, n_estimators=200, learning_rate=0.05, num_leaves=31,
                 max_depth=-1, min_child_samples=20, subsample=0.8,
                 colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0,
                 weight_mode=None, random_state=42, n_jobs=1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.weight_mode = weight_mode
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prediction_input(self, X):
        return _finite_csr(X)

    def fit(self, X, y):
        check_extension_dependencies(("lightgbm",))
        from lightgbm import LGBMClassifier
        X = _finite_csr(X)
        values = self._training_labels(X, y)
        parameters = self.get_params(deep=False).copy()
        parameters.pop("weight_mode")
        self.estimator_ = LGBMClassifier(
            **parameters, objective="binary", class_weight=self.effective_class_weights_ if self.weight_mode else None,
            zero_as_missing=False, use_missing=True, subsample_freq=1,
            max_bin=127, force_col_wise=True, deterministic=True, verbosity=-1)
        self.estimator_.fit(X, values)
        return self._finish_fit(X)


class FitLocalCatBoostClassifier(_FitLocalClassifier):
    """Native categories, fixed CPU resource limits and fit-local class weights."""

    def __init__(self, categorical_columns=(), iterations=200, depth=6,
                 learning_rate=0.05, l2_leaf_reg=3.0, random_strength=1.0,
                 rsm=1.0, weight_mode=None, random_state=42, n_jobs=1):
        self.categorical_columns = categorical_columns
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.rsm = rsm
        self.weight_mode = weight_mode
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prediction_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CatBoost requires its fitted native-category DataFrame representation.")
        if hasattr(self, "feature_names_in_") and list(X.columns) != self.feature_names_in_.tolist():
            raise ValueError("CatBoost feature names/order differ from training.")
        categorical = list(self.categorical_columns)
        if not set(categorical).issubset(X.columns):
            raise ValueError("CatBoost categorical allowlist is not present in the model inputs.")
        for column in categorical:
            if X[column].isna().any() or not X[column].map(lambda v: isinstance(v, str)).all():
                raise ValueError("CatBoost categories must be complete strings after deterministic missing-token replacement.")
        numeric = X.drop(columns=categorical)
        if not np.isfinite(numeric.to_numpy(dtype=np.float32)).all():
            raise ValueError("CatBoost numeric channels must be finite.")
        return X

    def fit(self, X, y):
        check_extension_dependencies(("catboost",))
        from catboost import CatBoostClassifier
        X = self._prediction_input(X)
        values = self._training_labels(X, y)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.cat_features_ = list(self.categorical_columns)
        self.estimator_ = CatBoostClassifier(
            iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg, random_strength=self.random_strength, rsm=self.rsm,
            cat_features=self.cat_features_,
            class_weights=self.effective_class_weights_ if self.weight_mode else None,
            loss_function="Logloss", eval_metric="Logloss", task_type="CPU",
            random_seed=self.random_state, thread_count=self.n_jobs,
            one_hot_max_size=2, max_ctr_complexity=1, border_count=64,
            used_ram_limit="2gb", boosting_type="Plain", allow_writing_files=False,
            use_best_model=False, verbose=False)
        self.estimator_.fit(X, values)
        return self._finish_fit(X)

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        # CatBoost's prediction API otherwise defaults to all available cores,
        # independently of the thread_count used for training.
        return self.estimator_.predict_proba(self._prediction_input(X), thread_count=self.n_jobs)


def make_extension_pipeline(model_name, set_name, variant="base", seed=42,
                            training_context="unspecified", estimator_jobs=1):
    """Fresh input-selection -> measured-wind -> columns -> extension model."""
    if model_name not in EXTENSION_MODELS:
        raise ValueError(f"Unknown extension candidate: {model_name}")
    check_extension_dependencies((model_name,))
    columns = model_feature_columns(set_name, variant)
    categorical = tuple(c for c in FEATURE_SETS[set_name]["categorical"] if c in columns)
    continuous = tuple(c for c in POLYNOMIAL_CONTINUOUS_COLUMNS if c in columns)
    scaled = model_name in ("logistic", "logistic_poly2")
    preprocessor = make_variant_preprocessor(set_name, variant, scaled=scaled,
                                            training_context=training_context)
    if model_name == "catboost":
        preprocessor.set_params(columns=NativeCategoricalColumns(set_name, variant))
        model = FitLocalCatBoostClassifier(categorical_columns=categorical,
                                          random_state=seed, n_jobs=estimator_jobs)
    else:
        original_columns = preprocessor.named_steps["columns"]
        preprocessor.set_params(columns=AuditedSparseColumns(
            transformer=original_columns, continuous_columns=continuous,
            quadratic=model_name == "logistic_poly2"))
        if model_name == "lightgbm":
            model = FitLocalLGBMClassifier(random_state=seed, n_jobs=estimator_jobs)
        else:
            model = FitLocalLogisticClassifier(random_state=seed, n_jobs=estimator_jobs)
    input_columns = columns + (list(WIND_METADATA_COLUMNS) if set_name != "A" else [])
    return Pipeline([("select", FeatureAllowlist(input_columns)),
                     ("preprocess", preprocessor), ("model", model)])


def extension_search_space(model_name, smoke=False):
    """Small finite spaces, with at least six choices per weighting arm in full mode."""
    if model_name not in EXTENSION_MODELS:
        raise ValueError(f"Unknown extension search space: {model_name}")
    if smoke:
        spaces = {
            "catboost": {"iterations": [8], "depth": [3], "learning_rate": [0.1],
                         "l2_leaf_reg": [3.0], "random_strength": [1.0], "rsm": [1.0]},
            "lightgbm": {"n_estimators": [8], "learning_rate": [0.1], "num_leaves": [7],
                         "max_depth": [3], "min_child_samples": [5], "subsample": [1.0],
                         "colsample_bytree": [1.0], "reg_alpha": [0.0], "reg_lambda": [1.0]},
            "logistic": {"C": [0.1]},
            "logistic_poly2": {"C": [0.1]},
        }
    else:
        spaces = {
            "catboost": {"iterations": [100, 200, 300], "depth": [4, 6],
                         "learning_rate": [0.03, 0.05, 0.1], "l2_leaf_reg": [3.0, 10.0],
                         "random_strength": [0.5, 1.0], "rsm": [0.8, 1.0]},
            "lightgbm": {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.05, 0.1],
                         "num_leaves": [15, 31], "max_depth": [-1, 8],
                         "min_child_samples": [20, 50], "subsample": [0.8, 1.0],
                         "colsample_bytree": [0.8, 1.0], "reg_alpha": [0.0, 0.1],
                         "reg_lambda": [1.0, 5.0]},
            "logistic": {"C": [0.001, 0.01, 0.1, 1.0, 3.0, 10.0]},
            "logistic_poly2": {"C": [0.001, 0.01, 0.1, 1.0, 3.0, 10.0]},
        }
    return {"model__" + key: value for key, value in
            {**spaces[model_name], "weight_mode": [None, "balanced"]}.items()}


def pilot_candidate(model_name):
    """Predetermined full-space candidate for resource estimation, never label selection."""
    candidates = {
        "catboost": {"iterations": 200, "depth": 6, "learning_rate": 0.05,
                     "l2_leaf_reg": 3.0, "random_strength": 1.0, "rsm": 1.0},
        "lightgbm": {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31,
                     "max_depth": -1, "min_child_samples": 20, "subsample": 0.8,
                     "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
        "logistic": {"C": 1.0}, "logistic_poly2": {"C": 1.0},
    }
    if model_name not in candidates:
        raise ValueError(f"Unknown pilot candidate: {model_name}")
    return {"model__" + key: value for key, value in
            {**candidates[model_name], "weight_mode": "balanced"}.items()}
