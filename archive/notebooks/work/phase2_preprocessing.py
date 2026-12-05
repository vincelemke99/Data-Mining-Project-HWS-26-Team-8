"""Training-local preprocessing, including measured-wind replacement.

Refit the complete pipeline inside every later training fold. Targets, IDs and
helper metadata are never output as additional model features.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from phase2_features import FEATURE_SETS, WIND_EVENTS, WIND_METADATA_COLUMNS, feature_columns


CATEGORICAL_MISSING_TOKEN = "__MISSING_CATEGORY__"
SPATIAL_VALUE_COLUMNS = (
    "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON", "ENDPOINT_DISPLACEMENT_KM",
)
SMALL_WIND_DONOR_GROUP = 10
PREPROCESSING_PARAMETERS = {
    "categorical_missing_token": CATEGORICAL_MISSING_TOKEN,
    "categorical_imputer": "constant; keep_empty_features=True",
    "one_hot": {"handle_unknown": "ignore", "sparse_output": True, "dtype": "float32"},
    "wind_replacement": "EG <- MG, ES <- MS; median by EVENT_TYPE, then same measured type across wind events; current training only",
    "wind_no_donors": "raise when a required replacement has no measured same-kind training donors",
    "wind_small_group_threshold": SMALL_WIND_DONOR_GROUP,
    "wind_small_group_policy": "flag donor counts 1..9; use the declared median without performance-based rule selection",
    "wind_metadata": list(WIND_METADATA_COLUMNS),
    "numeric_imputer": "median after wind replacement; keep_empty_features=True; all-empty training replacement=0 for remaining generic gaps",
    "numeric_indicators": "features=all after wind replacement; exclude spatial values and COORDS_MISSING; no EG/ES masking indicator",
    "scaled_path": "StandardScaler(with_mean=True, with_std=True) on imputed numeric values only",
    "tree_path": "unscaled imputed numeric values",
    "output": "CSR float32; always sparse concatenation; one fit at a time",
    "native_future_path": "native models must also fit measured-wind replacement inside each training fold",
}
LATER_MODEL_CONFIGURATIONS = {
    "unweighted": {"class_weight": None},
    "class_weighted": {
        "class_weight": "balanced",
        "scope": "compute only from each later model's training partition; no weights estimated in Phase 2",
    },
}


def _event_frame(frame, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame with an EVENT_ID index.")
    if (frame.index.name != "EVENT_ID" or frame.index.hasnans or not frame.index.is_unique
            or not frame.columns.is_unique):
        raise ValueError(f"{name} needs unique columns and a complete unique EVENT_ID index.")


def attach_wind_metadata(features, wind_metadata, set_name):
    """Align separate processing columns by EVENT_ID after model allowlisting.

    B/C require all helpers. The final ColumnTransformer drops them; A receives
    no helpers. An independently reordered metadata table is realigned by ID.
    """
    _event_frame(features, "features")
    columns = feature_columns(set_name)
    if not set(columns).issubset(features):
        raise ValueError(f"Missing model columns for {set_name}: {set(columns) - set(features)}")
    result = features.loc[:, columns].copy()
    if set_name == "A":
        return result
    _event_frame(wind_metadata, "wind_metadata")
    if wind_metadata.columns.tolist() != list(WIND_METADATA_COLUMNS):
        raise ValueError("wind_metadata must contain exactly the ordered WIND_METADATA_COLUMNS.")
    if set(result.index) != set(wind_metadata.index):
        raise ValueError("Feature and wind metadata EVENT_ID populations differ.")
    return result.join(wind_metadata.reindex(result.index), validate="one_to_one")


class MeasuredWindImputer(TransformerMixin, BaseEstimator):
    """Replace masked EG/ES using measured MG/MS in this training partition.

    MG is measured gust, MS measured sustained wind, EG estimated gust, and ES
    estimated sustained wind. Donors are positive finite MG/MS within WIND_EVENTS.
    Original EG/ES amounts must already be masked. No target is read.
    """

    def __init__(self, training_context="unspecified", small_group_threshold=SMALL_WIND_DONOR_GROUP):
        self.training_context = training_context
        self.small_group_threshold = small_group_threshold

    def _validated(self, X, operation):
        _event_frame(X, "wind pipeline input")
        required = ["EVENT_TYPE", "WIND_KT", *WIND_METADATA_COLUMNS]
        missing = set(required) - set(X)
        if missing:
            raise ValueError(f"Wind pipeline requires processing columns {sorted(missing)}; use attach_wind_metadata.")
        wind = X["EVENT_TYPE"].isin(WIND_EVENTS)
        kind = X["__WIND_MAGNITUDE_TYPE"]
        value = pd.to_numeric(X["WIND_KT"], errors="coerce")
        estimated = wind & kind.isin(["EG", "ES"])
        measured = wind & kind.isin(["MG", "MS"])
        anomalies = {
            "missing_wind_type": wind & kind.isna(),
            "unexpected_wind_type": wind & kind.notna() & ~kind.isin(["EG", "MG", "ES", "MS"]),
            "unexpected_nonwind_type": ~wind & ~kind.eq("NOT_APPLICABLE"),
            "missing_or_invalid_measured_wind": measured & (value.isna() | ~np.isfinite(value) | value.le(0)),
            "unmasked_estimated_wind": estimated & X["WIND_KT"].notna(),
            "invalid_structural_zero": ~wind & (value.isna() | value.ne(0)),
        }
        for column in WIND_METADATA_COLUMNS[1:]:
            if X[column].isna().any() or not X[column].map(lambda v: isinstance(v, (bool, np.bool_))).all():
                raise ValueError(f"{column} must contain complete booleans, not strings or missing values.")
        anomalies["mask_metadata_disagreement"] = X["__WIND_ESTIMATE_MASKED"].ne(estimated)
        anomalies["originally_missing_applicable_wind"] = X["__WIND_ORIGINAL_MISSING"]
        if "MAGNITUDE_TYPE" in X:
            anomalies["model_and_helper_type_disagreement"] = ~X["MAGNITUDE_TYPE"].eq(kind)
        rows = [{"training_context": self.training_context, "operation": operation,
                 "check": check, "count": int(mask.fillna(True).sum()),
                 "example_EVENT_IDs": X.index[mask.fillna(True)].tolist()[:8]}
                for check, mask in anomalies.items()]
        self.unexpected_audit_ = pd.DataFrame(rows)
        errors = self.unexpected_audit_.loc[self.unexpected_audit_["count"].gt(0)]
        if not errors.empty:
            raise ValueError("Unexpected wind measurement/type/masking input; investigate without generic imputation:\n" +
                             errors.to_string(index=False))
        return wind, kind, value, estimated

    def fit(self, X, y=None):
        wind, kind, value, estimated = self._validated(X, "fit")
        if not isinstance(self.small_group_threshold, int) or self.small_group_threshold < 1:
            raise ValueError("small_group_threshold must be a positive integer.")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.event_medians_, self.global_medians_ = {}, {}
        self.event_counts_, self.global_counts_ = {}, {}
        donor_rows = []
        for donor_type, recipient_type in [("MG", "EG"), ("MS", "ES")]:
            donors = wind & kind.eq(donor_type)
            amount = value.loc[donors]
            self.global_medians_[donor_type] = float(amount.median()) if len(amount) else np.nan
            self.global_counts_[donor_type] = len(amount)
            for event in WIND_EVENTS:
                local = value.loc[donors & X["EVENT_TYPE"].eq(event)]
                self.event_medians_[event, donor_type] = float(local.median()) if len(local) else np.nan
                self.event_counts_[event, donor_type] = len(local)
                donor_rows.append({"training_context": self.training_context, "scope": "event_type",
                    "EVENT_TYPE": event, "donor_type": donor_type, "recipient_type": recipient_type,
                    "donor_count": len(local), "median_knots": self.event_medians_[event, donor_type],
                    "small_group": 0 < len(local) < self.small_group_threshold})
            donor_rows.append({"training_context": self.training_context, "scope": "all_wind_events",
                "EVENT_TYPE": "ALL_WIND_EVENTS", "donor_type": donor_type, "recipient_type": recipient_type,
                "donor_count": len(amount), "median_knots": self.global_medians_[donor_type],
                "small_group": 0 < len(amount) < self.small_group_threshold})
        self.donor_groups_ = pd.DataFrame(donor_rows)
        self.fit_audit_ = pd.DataFrame([{
            "training_context": self.training_context, "training_records": len(X),
            "training_wind_records": int(wind.sum()), "MG_donors": self.global_counts_["MG"],
            "MS_donors": self.global_counts_["MS"], "masked_EG": int((estimated & kind.eq("EG")).sum()),
            "masked_ES": int((estimated & kind.eq("ES")).sum()),
            "unexpected_measurement_or_type_gaps": int(self.unexpected_audit_["count"].sum()),
            "small_group_threshold": self.small_group_threshold, "target_used": False,
        }])
        self.application_audits_ = []
        self.application_context_ = "transform"
        required_replacements = self._replacement_rows(X, kind, estimated)
        self.fit_replacement_audit_ = pd.DataFrame([
            {"training_context": self.training_context, "stage": "required_training_replacement", **row}
            for row in required_replacements])
        self.fit_audit_["training_replacements_required"] = int(estimated.sum())
        self.fit_audit_["training_fallback_groups"] = sum(row["fallback_used"] for row in required_replacements)
        self.fit_audit_["training_fallback_values"] = sum(
            row["replaced_values"] for row in required_replacements if row["fallback_used"])
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Label the training application explicitly; later transforms use no fit."""
        if fit_params:
            raise TypeError(f"Unsupported wind fit parameters: {sorted(fit_params)}")
        self.fit(X, y)
        self.application_context_ = "training"
        result = self.transform(X)
        self.application_context_ = "transform"
        return result

    def _replacement_rows(self, X, kind, estimated):
        rows = []
        for (event, recipient_type), count in X.loc[estimated].groupby(
                ["EVENT_TYPE", "__WIND_MAGNITUDE_TYPE"], sort=True, observed=True).size().items():
            donor_type = {"EG": "MG", "ES": "MS"}[recipient_type]
            local_count = self.event_counts_.get((event, donor_type), 0)
            fallback = local_count == 0
            donor_count = self.global_counts_[donor_type] if fallback else local_count
            median = (self.global_medians_[donor_type] if fallback
                      else self.event_medians_[event, donor_type])
            if not donor_count or not np.isfinite(median):
                raise ValueError(f"{self.training_context}: cannot replace {recipient_type} for {event!r}: "
                                 f"no measured {donor_type} donors in this training partition, "
                                 "including the same-kind all-wind fallback.")
            rows.append({"EVENT_TYPE": event, "recipient_type": recipient_type, "donor_type": donor_type,
                         "replaced_values": int(count), "fallback_used": fallback,
                         "donor_scope": "all_wind_events" if fallback else "event_type",
                         "donor_count": donor_count, "median_knots": median,
                         "small_donor_group": donor_count < self.small_group_threshold})
        return rows

    def transform(self, X):
        check_is_fitted(self, "donor_groups_")
        _event_frame(X, "wind pipeline input")
        if X.columns.tolist() != self.feature_names_in_.tolist():
            raise ValueError("Wind pipeline columns/order differ from the fitted input contract.")
        wind, kind, value, estimated = self._validated(X, "transform")
        rows = self._replacement_rows(X, kind, estimated)
        result = X.copy(deep=True)
        context = {"training_context": self.training_context,
                   "application_context": self.application_context_,
                   "application_call": len(self.application_audits_), "records": len(X),
                   "wind_records": int(wind.sum()),
                   "unexpected_measurement_or_type_gaps": int(self.unexpected_audit_["count"].sum())}
        for row in rows:
            mask = estimated & X["EVENT_TYPE"].eq(row["EVENT_TYPE"]) & kind.eq(row["recipient_type"])
            result.loc[mask, "WIND_KT"] = row["median_knots"]
        if not rows:
            rows = [{"EVENT_TYPE": "NONE", "recipient_type": "NONE", "donor_type": "NONE",
                     "replaced_values": 0, "fallback_used": False, "donor_scope": "none",
                     "donor_count": 0, "median_knots": np.nan, "small_donor_group": False}]
        self.application_audits_.append(pd.DataFrame([{**context, **row} for row in rows]))
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        if names.tolist() != self.feature_names_in_.tolist():
            raise ValueError("Feature names differ from the fitted wind input.")
        return names.copy()


def _categorical_array(values):
    """Normalize missing sentinels, without learning or ordinal coding."""
    frame = pd.DataFrame(values)
    result = frame.astype(object).to_numpy(copy=True)
    result[pd.isna(result)] = np.nan
    present = ~pd.isna(result)
    result[present] = result[present].astype(str)
    return result


def _numeric_array(values):
    return pd.DataFrame(values).to_numpy(dtype=np.float32, na_value=np.nan)


class SparseColumnTransformer(ColumnTransformer):
    """Always concatenate sparse blocks to CSR; preserve sklearn clone support."""

    def _hstack(self, Xs, *, n_samples):
        self.sparse_output_ = True
        result = sparse.hstack(Xs, format="csr", dtype=np.float32)
        result.eliminate_zeros()
        if result.shape[0] != n_samples:
            raise ValueError("Preprocessing changed the number of records.")
        return result


def make_preprocessor(set_name, scaled=True, training_context="unspecified"):
    """Return a fresh cloneable wind -> allowlist/encoding preprocessing pipeline."""
    if set_name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {set_name!r}")
    specification = FEATURE_SETS[set_name]
    categorical = list(specification["categorical"])
    numeric = list(specification["numeric"])
    assert len(categorical) == len(set(categorical))
    assert len(numeric) == len(set(numeric))
    assert not set(categorical).intersection(numeric)
    numeric_values = [c for c in numeric if c != "COORDS_MISSING"]
    numeric_missing = [c for c in numeric_values if c not in SPATIAL_VALUE_COLUMNS]
    categorical_pipeline = Pipeline([
        ("normalize_missing", FunctionTransformer(_categorical_array, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="constant", fill_value=CATEGORICAL_MISSING_TOKEN,
                                  keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
    ])
    numeric_steps = [
        ("normalize_missing", FunctionTransformer(_numeric_array, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scaled:
        numeric_steps.append(("scaler", StandardScaler(with_mean=True, with_std=True)))
    transformers = [
        ("categorical", categorical_pipeline, categorical),
        ("numeric", Pipeline(numeric_steps), numeric_values),
        ("numeric_missing", Pipeline([
            ("normalize_missing", FunctionTransformer(_numeric_array, feature_names_out="one-to-one")),
            ("indicator", MissingIndicator(features="all", sparse=True, error_on_new=False)),
        ]), numeric_missing),
    ]
    if "COORDS_MISSING" in numeric:
        transformers.append(("coords_missing", FunctionTransformer(_numeric_array, feature_names_out="one-to-one"),
                             ["COORDS_MISSING"]))
    columns = SparseColumnTransformer(
        transformers=transformers, remainder="drop", sparse_threshold=1.0,
        n_jobs=1, verbose_feature_names_out=True,
    )
    return Pipeline([
        ("wind", "passthrough" if set_name == "A" else MeasuredWindImputer(training_context=training_context)),
        ("columns", columns),
    ])


def _unknown_categories(preprocessor, frame, categorical, context):
    """Count ignored unknown cells/records against this fit's vocabulary."""
    encoder = preprocessor.named_steps["columns"].named_transformers_["categorical"].named_steps["onehot"]
    values = _categorical_array(frame[categorical])
    values[pd.isna(values)] = CATEGORICAL_MISSING_TOKEN
    any_unknown = np.zeros(len(frame), dtype=bool)
    rows = []
    for i, (column, vocabulary) in enumerate(zip(categorical, encoder.categories_)):
        unknown = ~pd.Series(values[:, i], copy=False).isin(vocabulary).to_numpy()
        any_unknown |= unknown
        distinct = pd.unique(values[unknown, i])
        rows.append({
            **context, "column": column, "unknown_cells": int(unknown.sum()),
            "unknown_distinct": len(distinct), "unknown_examples": " | ".join(map(str, distinct[:5])),
            "training_categories": len(vocabulary),
        })
    return rows, int(any_unknown.sum()), int(sum(row["unknown_cells"] for row in rows))


def _matrix_summary(matrix, context, unknown_rows, unknown_cells, all_empty):
    if not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float32:
        raise AssertionError("Expected CSR float32 output.")
    finite = bool(np.isfinite(matrix.data).all())
    if not finite:
        raise AssertionError(f"Non-finite transformed data: {context}")
    cells = int(matrix.shape[0]) * int(matrix.shape[1])
    return {
        **context, "rows": matrix.shape[0], "features": matrix.shape[1],
        "dtype": str(matrix.dtype), "sparse_format": matrix.format,
        "nnz": int(matrix.nnz), "density": matrix.nnz / cells if cells else 0.0,
        "matrix_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
        "all_finite": finite, "unknown_category_rows": unknown_rows,
        "unknown_category_cells": unknown_cells,
        "all_empty_training_numeric": " | ".join(all_empty),
    }


def run_preprocessing_demo(features, manifest, wind_metadata):
    """Check internal fits and development -> holdout/application sequentially.

    Return six tables: matrix summaries, output names, unknown categories, wind
    donor parameters, wind fit audits, and wind application/fallback audits.
    Only small audits survive; no fitted object or transformed matrix is exported.
    """
    _event_frame(features, "features")
    membership = manifest.set_index("EVENT_ID").reindex(features.index)
    if membership["part"].isna().any() or not manifest["EVENT_ID"].is_unique:
        raise ValueError("Split manifest does not cover the features uniquely.")
    if set(manifest["EVENT_ID"]) != set(features.index):
        raise ValueError("Split and feature EVENT_ID populations differ.")
    internal_folds = sorted(membership.loc[membership["part"].eq("dev"), "cv_fold"].unique())
    if internal_folds != list(range(5)):
        raise ValueError(f"Expected development folds 0..4, got {internal_folds}.")
    contexts = []
    for fold in internal_folds:
        contexts.append((
            f"internal_{fold}", membership["part"].eq("dev") & membership["cv_fold"].ne(fold),
            [("validation", membership["part"].eq("dev") & membership["cv_fold"].eq(fold))],
        ))
    contexts.append((
        "development", membership["part"].eq("dev"),
        [("holdout", membership["part"].eq("holdout")),
         ("application", membership["part"].eq("unlabeled"))],
    ))
    summaries, feature_names, unknown_rows = [], [], []
    wind_parameters, wind_fits, wind_applications = [], [], []
    for set_name, specification in FEATURE_SETS.items():
        inputs = attach_wind_metadata(features, wind_metadata, set_name)
        for scaled in (True, False):
            path = "scaled" if scaled else "unscaled"
            template = make_preprocessor(set_name, scaled=scaled)
            clone_probe = clone(template)
            assert clone_probe is not template and not hasattr(clone_probe.named_steps["columns"], "transformers_")
            del clone_probe
            for fit_context, train_mask, destinations in contexts:
                preprocessor = clone(template)
                fit_info = {"set": set_name, "path": path, "fit_context": fit_context}
                if set_name != "A":
                    preprocessor.set_params(wind__training_context=f"{set_name}/{path}/{fit_context}")
                train = inputs.loc[train_mask]
                numeric_values = [c for c in specification["numeric"] if c != "COORDS_MISSING"]
                all_empty = [c for c in numeric_values if train[c].isna().all()]
                matrix = preprocessor.fit_transform(train)
                names = preprocessor.get_feature_names_out()
                width = matrix.shape[1]
                assert len(names) == width and len(set(names)) == width
                assert not any(helper in name for name in names for helper in WIND_METADATA_COLUMNS)
                if set_name == "B":
                    assert not any("MAGNITUDE_TYPE" in name for name in names)
                assert not any(name.endswith(c + "_MISSING") for name in names for c in SPATIAL_VALUE_COLUMNS)
                feature_names.extend({**fit_info, "position": i, "feature_name": name}
                                     for i, name in enumerate(names))
                info = {**fit_info, "partition": "training"}
                rows, unseen_rows, unseen_cells = _unknown_categories(preprocessor, train, specification["categorical"], info)
                assert unseen_cells == 0
                unknown_rows.extend(rows)
                summaries.append(_matrix_summary(matrix, info, unseen_rows, unseen_cells, all_empty))
                del matrix, train
                for partition, mask in destinations:
                    frame = inputs.loc[mask]
                    if set_name != "A":
                        preprocessor.named_steps["wind"].application_context_ = partition
                    transformed = preprocessor.transform(frame)
                    assert transformed.shape[1] == width
                    info = {**fit_info, "partition": partition}
                    rows, unseen_rows, unseen_cells = _unknown_categories(preprocessor, frame, specification["categorical"], info)
                    unknown_rows.extend(rows)
                    summaries.append(_matrix_summary(transformed, info, unseen_rows, unseen_cells, all_empty))
                    del transformed, frame
                if set_name != "A":
                    fitted_wind = preprocessor.named_steps["wind"]
                    wind_parameters.append(fitted_wind.donor_groups_.assign(**fit_info))
                    wind_fits.append(fitted_wind.fit_audit_.assign(**fit_info))
                    wind_applications.extend(table.assign(**fit_info) for table in fitted_wind.application_audits_)
                del preprocessor
                gc.collect()
        del inputs
    return (pd.DataFrame(summaries), pd.DataFrame(feature_names), pd.DataFrame(unknown_rows),
            pd.concat(wind_parameters, ignore_index=True), pd.concat(wind_fits, ignore_index=True),
            pd.concat(wind_applications, ignore_index=True))
