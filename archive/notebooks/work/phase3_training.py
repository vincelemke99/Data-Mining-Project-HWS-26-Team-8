"""Reproducible, resumable development-only nested model comparison.

Each checkpoint is one fixed procedure / stored outer fold. Incomplete chunks
are replaced, never appended. Holdout/application rows cannot enter this runner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from contextlib import redirect_stdout

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from threadpoolctl import threadpool_limits

from phase2_io import file_sha256, write_csv_gz
from phase2_features import WIND_EVENTS, WIND_METADATA_COLUMNS
from phase2_preprocessing import attach_wind_metadata
from phase3_data import grouped_folds, smoke_development_ids
from phase3_models import (ABLATIONS, BASELINES, EXTENSION_MODEL_NAMES, XGBOOST_SPARSE_POLICY,
                           check_xgboost, make_pipeline, model_feature_columns, search_space)
from phase3_procedure import (calibration_bins, evaluate_scores, fit_procedure,
                              procedure_roles, score_bundle)


@dataclass(frozen=True)
class RunConfig:
    run_mode: str = "smoke"
    run_id: str = "phase3_v1"
    seed: int = 42
    n_iter: int = 12
    smoke_n_iter: int = 2
    smoke_max_events: int = 1500
    inner_folds: int = 3
    models: tuple = ("decision_tree", "linear_svc", "random_forest", "xgboost")
    feature_sets: tuple = ("A", "B", "C")
    calibrations: tuple = ("none",)
    tune_threshold: bool = True
    selection_metric: str = "f2"
    ablations: tuple = ()
    search_jobs: int = 1
    estimator_jobs: int = 1
    include_baselines: bool = True
    search_verbose: int = 0
    notebook_name: str = "03_model_training_tuning.ipynb"
    retain_outer_models: bool = False
    fit_final_development: bool = True

    def validate(self):
        if self.run_mode not in {"smoke", "full"}:
            raise ValueError("run_mode must be smoke or full; no implicit fallback exists.")
        if self.seed != 42 or self.inner_folds != 3:
            raise ValueError("Core protocol requires seed 42 and three inner grouped folds.")
        if not self.run_id or Path(self.run_id).name != self.run_id or self.run_id in {".", ".."}:
            raise ValueError("run_id must be a single directory name.")
        if self.selection_metric not in {"f2", "f1", "precision", "recall"}:
            raise ValueError("Unsupported declared selection metric.")
        if self.search_jobs != 1 or self.estimator_jobs not in (1, 2):
            raise ValueError("One fit at a time; model thread limit must be one or two.")
        if not isinstance(self.include_baselines, bool) or not isinstance(self.search_verbose, int) or self.search_verbose < 0:
            raise ValueError("Use an explicit baseline switch and nonnegative search verbosity.")
        if self.notebook_name not in {"03_model_training_tuning.ipynb", "03b_model_extensions.ipynb"}:
            raise ValueError("Unknown notebook identity source.")
        if not self.models or not set(self.models) <= {"decision_tree", "linear_svc", "random_forest", "xgboost", *EXTENSION_MODEL_NAMES}:
            raise ValueError("Unknown or empty model configuration.")
        if tuple(self.feature_sets) != ("A", "B", "C"):
            raise ValueError("Core benchmark always compares A/B/C on identical development events.")
        if not self.calibrations or not set(self.calibrations) <= {"none", "sigmoid", "isotonic"}:
            raise ValueError("Invalid explicit calibration configuration.")
        if not set(self.ablations) <= set(ABLATIONS):
            raise ValueError("Unknown ablation.")
        for values in (self.models, self.calibrations, self.ablations):
            if len(values) != len(set(values)):
                raise ValueError("Duplicate configurations are not allowed.")
        if min(self.n_iter, self.smoke_n_iter) < 2 or self.n_iter % 2 or self.smoke_n_iter % 2:
            raise ValueError("Use positive even search budgets >=2 to compare both weight arms.")
        return self


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.floating):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _warning_records(caught):
    counts = Counter((w.category.__name__, str(w.message)) for w in caught)
    return [{"category": category, "message": message, "count": count}
            for (category, message), count in counts.items()]


class _ProgressTee:
    """Mirror serial inner-search progress to its checkpoint and the notebook."""

    def __init__(self, output, log):
        self.output = output
        self.log = log

    def write(self, value):
        self.output.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.output.flush()
        self.log.flush()


def runtime_versions():
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib",
                "nbformat", "nbclient", "ipykernel", "threadpoolctl")
    installed = list(packages)
    for optional in ("catboost", "lightgbm", "psutil"):
        try:
            importlib.metadata.version(optional)
        except importlib.metadata.PackageNotFoundError:
            continue
        installed.append(optional)
    return {"sys.executable": sys.executable, "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in installed}}


def configurations(config):
    tasks = []
    for calibration in config.calibrations:
        for model in BASELINES if config.include_baselines else ():
            tasks.append((model, "A", "base", calibration))
        for model in config.models:
            for feature_set in config.feature_sets:
                tasks.append((model, feature_set, "base", calibration))
            for variant in config.ablations:
                tasks.append((model, "C", variant, calibration))
    return tasks


def fit_budget(config):
    """Exact number of classifier fits for the declared search protocol."""
    config.validate()
    budget = config.smoke_n_iter if config.run_mode == "smoke" else config.n_iter
    tasks = configurations(config)
    outer_search = sum(m not in BASELINES for m, _, _, _ in tasks) * 5 * budget * 3
    outer_retained = len(tasks) * 5
    # Final chosen family may be a baseline, so report a bounded total.
    final_min = int(config.fit_final_development and config.run_mode == "full")
    final_max = final_min * (budget * 3 + 1)
    if final_min and not config.include_baselines:
        final_min = final_max
    return {"mode": config.run_mode, "procedure_configurations": len(tasks),
            "outer_folds": 5, "inner_folds": 3, "candidates_per_search": budget,
            "outer_search_classifier_fits": outer_search,
            "outer_retained_classifier_fits": outer_retained,
            "final_development_classifier_fits_min": final_min,
            "final_development_classifier_fits_max": final_max,
            "total_classifier_fits_min": outer_search + outer_retained + final_min,
            "total_classifier_fits_max": outer_search + outer_retained + final_max,
            "optional_outer_calibrator_fits": sum(c != "none" for _, _, _, c in tasks) * 5,
            "optional_final_calibrator_fits_max": int(bool(final_min) and any(c != "none" for c in config.calibrations)),
            "concurrent_fits": 1, "early_stopping": False,
            "model_threads_limit": config.estimator_jobs,
            "logistic_thread_note": "liblinear has no effective n_jobs parallel solver; no two-thread speedup assumed",
            "wall_time_estimate": "Not asserted before measurement; full run may take hours."}


def balanced_candidates(model, config):
    """Pre-sample equal weight arms, then evaluate every candidate via RandomizedSearchCV."""
    budget = config.smoke_n_iter if config.run_mode == "smoke" else config.n_iter
    space = search_space(model, smoke=config.run_mode == "smoke")
    weight_key = "model__weight_mode" if model in ("xgboost", *EXTENSION_MODEL_NAMES) else "model__class_weight"
    candidates = []
    for arm_index, weight in enumerate((None, "balanced")):
        local = {**space, weight_key: [weight]}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            samples = list(ParameterSampler(local, n_iter=budget // 2,
                                            random_state=config.seed + arm_index))
        if len(samples) != budget // 2:
            raise ValueError("Search space cannot supply the equal declared weighting budget.")
        candidates.extend({key: [value] for key, value in sample.items()} for sample in samples)
    return candidates


def search_metric(estimator, X, y, metric="f2"):
    bundle = score_bundle(estimator, X)
    prediction = (bundle["score"] >= bundle["default_threshold"]).astype("int8")
    if metric in {"f1", "f2"}:
        return fbeta_score(y, prediction, beta=2 if metric == "f2" else 1, zero_division=0)
    function = precision_score if metric == "precision" else recall_score
    return function(y, prediction, zero_division=0)


def assert_development(data, ids):
    ids = pd.Index(ids, name="EVENT_ID")
    if not ids.is_unique or ids.hasnans or not ids.isin(data.manifest.index).all():
        raise ValueError("Complete unique known EVENT_IDs are required.")
    if not data.manifest.loc[ids, "part"].eq("dev").all() or data.labels.loc[ids].isna().any():
        raise ValueError("Only known-label development events may enter Phase-3 learning.")
    if set(data.manifest.loc[ids, "cv_fold"]) != set(range(5)):
        raise ValueError("All five stored development folds are mandatory, including smoke.")
    return ids


def _checkpoint_valid(directory):
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    required = {"fit.json", "procedure_roles.csv", "inner_folds.csv", "warnings.json",
                "wind_donors.csv.gz", "search_results.csv.gz"}
    if directory.name.startswith("fold_"):
        required |= {"oof.csv.gz", "metrics.csv.gz", "runtime.json", "calibration_curve.csv.gz"}
    elif directory.name == "final_development":
        required |= {"procedure.joblib", "persistence.json"}
    else:
        required = set()
    if not required.issubset(saved["sha256"]):
        raise ValueError(f"Incomplete completed-checkpoint manifest: {directory}")
    for name, expected in saved["sha256"].items():
        if not (directory / name).exists() or file_sha256(directory / name) != expected:
            raise ValueError(f"Corrupt completed checkpoint: {directory / name}")
    return True


def _complete(directory):
    write_json(directory / "complete.json", {"sha256": {
        p.name: file_sha256(p) for p in sorted(directory.iterdir())
        if p.is_file() and p.name != "complete.json"}})


def _assignments(X, y, groups, config, fold):
    role_seed = 4299 if fold == "final" else 4200 + int(fold)
    inner_seed = 42099 if fold == "final" else 42000 + int(fold)
    roles = procedure_roles(X, y, groups, calibration=config["calibration"],
                            tune_threshold=config["tune_threshold"], seed=role_seed)
    base = roles.eq("base")
    inner = grouped_folds(y.loc[base], groups.loc[base], n_splits=3, seed=inner_seed)
    role_table = pd.DataFrame({"EPISODE_ID": groups, "procedure_role": roles})
    inner_table = pd.DataFrame({"EPISODE_ID": groups.loc[base], "inner_fold": -1})
    for number, (_, validation) in enumerate(inner):
        inner_table.iloc[validation, inner_table.columns.get_loc("inner_fold")] = number
    return roles, inner, role_table, inner_table, role_seed, inner_seed


def _fit_training_only(X, y, groups, model, feature_set, variant, calibration, config, fold, directory):
    """This function has no outer validation input, including no validation labels."""
    start = time.perf_counter()
    roles, inner, role_table, inner_table, role_seed, inner_seed = _assignments(
        X, y, groups, {"calibration": calibration, "tune_threshold": config.tune_threshold}, fold)
    role_table.to_csv(directory / "procedure_roles.csv", index=True)
    inner_table.to_csv(directory / "inner_folds.csv", index=True)
    template = make_pipeline(model, feature_set, variant=variant, seed=config.seed,
                             training_context=str(directory.name), estimator_jobs=config.estimator_jobs)
    chosen = {}
    search_seconds = 0.0
    if model not in BASELINES:
        candidates = balanced_candidates(model, config)
        write_json(directory / "candidate_configurations.json", candidates)
        base = roles.eq("base")
        search = RandomizedSearchCV(template, param_distributions=candidates,
            n_iter=len(candidates), scoring=partial(search_metric, metric=config.selection_metric),
            cv=inner, refit=False, n_jobs=1, pre_dispatch=1, random_state=config.seed,
            error_score="raise", return_train_score=False, verbose=config.search_verbose)
        search_start = time.perf_counter()
        with (directory / "inner_search.log").open("w") as log:
            with redirect_stdout(_ProgressTee(sys.stdout, log)):
                search.fit(X.loc[base], y.loc[base].astype("int8"))
        search_seconds = time.perf_counter() - search_start
        results = pd.DataFrame(search.cv_results_)
        # Store actual candidate dicts as JSON, not Python repr.
        results["params"] = results["params"].map(lambda v: json.dumps(_jsonable(v), sort_keys=True))
        write_csv_gz(results, directory / "search_results.csv.gz")
        chosen = search.best_params_
        template = clone(template).set_params(**chosen)
        del search
    else:
        write_json(directory / "candidate_configurations.json", [])
        write_csv_gz(pd.DataFrame(columns=["params", "mean_test_score", "rank_test_score"]),
                     directory / "search_results.csv.gz")
    procedure = fit_procedure(template, X, y, groups, calibration=calibration,
        tune_threshold=config.tune_threshold, selection_metric=config.selection_metric,
        seed=role_seed, context=f"{model}/{feature_set}/{variant}/{fold}", roles=roles)
    counts = y.loc[roles.eq("base")].value_counts().sort_index().to_dict()
    fitted_model = procedure.base_estimator_.named_steps["model"]
    fitted_preprocess = procedure.base_estimator_.named_steps.get("preprocess")
    weight_mode = getattr(fitted_model, "weight_mode", getattr(fitted_model, "class_weight", None))
    weights = ({c: sum(counts.values()) / (2 * n) for c, n in counts.items()}
               if weight_mode == "balanced" and model != "xgboost" else None)
    donor_columns = ["EVENT_TYPE", "__WIND_MAGNITUDE_TYPE", "WIND_KT"]
    if feature_set != "A" and model not in BASELINES:
        base_input = X.loc[roles.eq("base")]
        donors = base_input.EVENT_TYPE.isin(WIND_EVENTS) & base_input.__WIND_MAGNITUDE_TYPE.isin(["MG", "MS"])
        donor_events = base_input.loc[donors, donor_columns].reset_index()
    else:
        donor_events = pd.DataFrame(columns=["EVENT_ID", *donor_columns])
    write_csv_gz(donor_events, directory / "wind_donor_events.csv.gz")
    write_json(directory / "fit.json", {"best_params": chosen,
        "hyperparameter_selection_scope": "base role only; inner three episode-disjoint folds",
        "role_seed": role_seed, "inner_seed": inner_seed,
        "search_seconds": search_seconds, "training_seconds": time.perf_counter() - start,
        "procedure": procedure.fit_summary_,
        "actual_base_class_counts": counts, "class_weight_mode": weight_mode,
        "effective_balanced_class_weights": weights,
        "effective_model_class_weights": getattr(fitted_model, "effective_class_weights_", None),
        "model_thread_limit": config.estimator_jobs,
        "representation_audit": getattr(fitted_preprocess.named_steps["columns"], "audit_", None)
            if fitted_preprocess is not None else None,
        "effective_scale_pos_weight": getattr(fitted_model, "scale_pos_weight_", None),
        "raw_model_features": model_feature_columns(feature_set, variant) if model not in BASELINES
        else (["EVENT_TYPE"] if model == "event_type" else []),
        "XGBoost_sparse_policy": XGBOOST_SPARSE_POLICY if model == "xgboost" else None})
    return procedure


def _export_wind(procedure, directory):
    pipeline = procedure.base_estimator_
    preprocess = pipeline.named_steps.get("preprocess")
    wind = preprocess.named_steps["wind"] if preprocess is not None else None
    for filename, attribute in (("wind_donors.csv.gz", "donor_groups_"),
                                ("wind_fit.csv.gz", "fit_audit_"),
                                ("wind_replacements.csv.gz", "fit_replacement_audit_")):
        value = getattr(wind, attribute, pd.DataFrame(columns=["not_applicable"]))
        write_csv_gz(value, directory / filename)
    audits = getattr(wind, "application_audits_", [])
    write_csv_gz(pd.concat(audits, ignore_index=True) if audits else
                 pd.DataFrame(columns=["not_applicable"]), directory / "wind_applications.csv.gz")
    if preprocess is not None:
        names = preprocess.named_steps["columns"].get_feature_names_out()
        if any(helper in str(name) for name in names for helper in WIND_METADATA_COLUMNS):
            raise AssertionError("Wind processing metadata leaked into classifier features.")
        pd.DataFrame({"transformed_feature": names}).to_csv(directory / "model_features.csv", index=False)


def _persist_check(procedure, X, directory, retain):
    path = directory / "procedure.joblib"
    joblib.dump(procedure, path, compress=3)
    restored = joblib.load(path)
    before, after = score_bundle(procedure, X), score_bundle(restored, X)
    for key in ("raw_score", "score", "probability"):
        if before[key] is not None:
            np.testing.assert_array_equal(before[key], after[key])
    np.testing.assert_array_equal(procedure.predict(X), restored.predict(X))
    if not retain:
        path.unlink()
    return {"identical_predictions_after_reload": True, "model_retained": retain}


def _outer_chunk(data, development_ids, task, fold, config, directory):
    model, feature_set, variant, calibration = task
    directory.mkdir(parents=True, exist_ok=True)
    fold_values = data.manifest.loc[development_ids, "cv_fold"]
    train_ids, validation_ids = development_ids[fold_values.ne(fold)], development_ids[fold_values.eq(fold)]
    train_groups = data.metadata.loc[train_ids, "EPISODE_ID"]
    if set(train_groups) & set(data.metadata.loc[validation_ids, "EPISODE_ID"]):
        raise ValueError("Stored outer fold has overlapping episodes.")
    inputs = attach_wind_metadata(data.features.loc[development_ids], data.wind.loc[development_ids], feature_set)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=config.estimator_jobs):
        warnings.simplefilter("always")
        procedure = _fit_training_only(inputs.loc[train_ids], data.labels.loc[train_ids],
            train_groups, model, feature_set, variant, calibration, config, fold, directory)
        bundle = score_bundle(procedure, inputs.loc[validation_ids])
        rows = []
        for threshold_name, threshold in (("standard", procedure.default_threshold_), ("training_selected", procedure.threshold_)):
            rows.append({"threshold_name": threshold_name, **evaluate_scores(
                data.labels.loc[validation_ids], bundle, threshold)})
        write_csv_gz(pd.DataFrame(rows), directory / "metrics.csv.gz")
        support = data.metadata.loc[train_ids].groupby("EVENT_TYPE").agg(
            train_events=("EPISODE_ID", "size"), train_episodes=("EPISODE_ID", "nunique"))
        # Also report actual fitted base support, distinct from all outer training.
        base_ids = procedure.role_assignments_.index[procedure.role_assignments_.procedure_role.eq("base")]
        fitted_support = data.metadata.loc[base_ids].groupby("EVENT_TYPE").agg(
            base_train_events=("EPISODE_ID", "size"), base_train_episodes=("EPISODE_ID", "nunique"))
        oof = pd.DataFrame({"EVENT_ID": validation_ids, "y_true": data.labels.loc[validation_ids].to_numpy(),
            "model": model, "feature_set": feature_set, "variant": variant, "calibration": calibration,
            "outer_fold": fold, "raw_score_kind": bundle["raw_score_kind"], "raw_score": bundle["raw_score"],
            "score_kind": bundle["score_kind"], "score": bundle["score"],
            "probability": bundle["probability"] if bundle["probability"] is not None else np.nan,
            "standard_threshold": procedure.default_threshold_, "threshold": procedure.threshold_,
            "prediction_standard": (bundle["score"] >= procedure.default_threshold_).astype("int8"),
            "prediction": (bundle["score"] >= procedure.threshold_).astype("int8"),
            "EVENT_TYPE": data.metadata.loc[validation_ids, "EVENT_TYPE"].to_numpy()})
        oof = oof.join(support, on="EVENT_TYPE").join(fitted_support, on="EVENT_TYPE")
        for column in ("train_events", "train_episodes", "base_train_events", "base_train_episodes"):
            oof[column] = oof[column].fillna(0).astype("int64")
        oof["base_support_stratum"] = pd.cut(oof.base_train_events, [-1, 0, 9, np.inf], labels=["0", "1-9", ">=10"])
        write_csv_gz(oof, directory / "oof.csv.gz")
        write_csv_gz(calibration_bins(data.labels.loc[validation_ids], bundle), directory / "calibration_curve.csv.gz")
        _export_wind(procedure, directory)
        persistence = _persist_check(procedure, inputs.loc[validation_ids], directory, config.retain_outer_models)
    write_json(directory / "warnings.json", _warning_records(caught))
    write_json(directory / "runtime.json", {"seconds": time.perf_counter() - start, **persistence})
    _complete(directory)


def validate_oof(oof, development_ids, tasks, manifest=None, labels=None):
    keys = ["model", "feature_set", "variant", "calibration"]
    if oof.duplicated(keys + ["EVENT_ID"]).any():
        raise ValueError("Duplicate outer OOF entries detected.")
    expected = set(development_ids)
    if len(oof) != len(tasks) * len(expected):
        raise ValueError("Incomplete OOF total coverage.")
    actual_tasks = set()
    for task, table in oof.groupby(keys, sort=False, dropna=False):
        actual_tasks.add(task)
        if set(table.EVENT_ID) != expected or set(table.outer_fold) != set(range(5)):
            raise ValueError(f"Incomplete outer OOF coverage for {task}.")
    if actual_tasks != set(tasks):
        raise ValueError("OOF task configuration differs from the declared benchmark.")
    if manifest is not None:
        if not np.array_equal(oof.outer_fold.to_numpy(), manifest.loc[oof.EVENT_ID, "cv_fold"].to_numpy()):
            raise ValueError("OOF fold assignments differ from the stored manifest.")
    if labels is not None:
        if not np.array_equal(oof.y_true.to_numpy(), labels.loc[oof.EVENT_ID].to_numpy()):
            raise ValueError("OOF labels differ from EVENT_ID-aligned development labels.")
    return True


def _summarize(directory, ids, tasks, config, data):
    tables, metrics = [], []
    for number, task in enumerate(tasks):
        for fold in range(5):
            chunk = directory / "outer" / f"{number:03d}_{task[0]}_{task[1]}_{task[2]}_{task[3]}" / f"fold_{fold}"
            tables.append(pd.read_csv(chunk / "oof.csv.gz"))
            metrics.append(pd.read_csv(chunk / "metrics.csv.gz").assign(
                model=task[0], feature_set=task[1], variant=task[2], calibration=task[3], outer_fold=fold))
    oof, fold_metrics = pd.concat(tables, ignore_index=True), pd.concat(metrics, ignore_index=True)
    validate_oof(oof, ids, tasks, data.manifest, data.labels)
    write_csv_gz(oof, directory / "outer_oof.csv.gz")
    write_csv_gz(fold_metrics, directory / "outer_fold_metrics.csv.gz")
    keys = ["model", "feature_set", "variant", "calibration", "threshold_name"]
    measures = [c for c in fold_metrics if c not in keys + ["outer_fold"]]
    summary = fold_metrics.groupby(keys, sort=True)[measures].mean().reset_index()
    write_csv_gz(summary, directory / "comparison.csv.gz")
    metric = {"f2": "f2_positive", "f1": "f1_positive", "precision": "precision_positive", "recall": "recall_positive"}[config.selection_metric]
    threshold_name = "training_selected" if config.tune_threshold else "standard"
    eligible = summary.loc[summary.threshold_name.eq(threshold_name)].copy()
    eligible = eligible.sort_values([metric, "model", "feature_set", "variant", "calibration"],
                                    ascending=[False, True, True, True, True], kind="stable")
    winner = eligible.iloc[0]
    deferred = (not config.fit_final_development and not config.include_baselines
                and set(config.models).issubset(EXTENSION_MODEL_NAMES))
    selection = {"status": ("technical smoke only; no scientific ranking or final selection" if config.run_mode == "smoke"
                            else "exploratory extension comparison completed; joint selection deferred" if deferred
                            else "development selection completed"),
        "rule": f"Maximum unweighted mean of five outer-fold {metric} at {threshold_name}; exact ties lexical model/set/variant/calibration",
        "interpretation": "Each fixed procedure has outer validation. The selected winner's same OOF score is selection-affected, not an independent assessment of model-family selection. Phase 4 holdout remains untouched.",
        "selected_configuration": None if config.run_mode == "smoke" or deferred else {k: winner[k] for k in keys if k != "threshold_name"},
        "selected_mean_metric": None if config.run_mode == "smoke" or deferred else winner[metric],
        "joint_selection_deferred": deferred}
    write_json(directory / "selection.json", selection)
    return oof, fold_metrics, selection


def diagnostics(oof):
    """Development-only EVENT_TYPE/support diagnostics; no post-OOF threshold fit."""
    rows = []
    task_keys = ["model", "feature_set", "variant", "calibration"]
    for grouping in ("EVENT_TYPE", "base_support_stratum"):
        for values, table in oof.groupby(task_keys + [grouping], observed=True, dropna=False):
            probability = table.probability.to_numpy() if table.probability.notna().all() else None
            # A row-specific training threshold is already frozen in its outer fold.
            bundle = {"score": table.score.to_numpy(), "probability": probability, "default_threshold": 0.5}
            default = evaluate_scores(table.y_true, bundle, table.standard_threshold.to_numpy())
            selected = evaluate_scores(table.y_true, bundle, table.threshold.to_numpy())
            for threshold_name, result in (("standard", default), ("training_selected", selected)):
                rows.append({**dict(zip(task_keys, values[:-1])), "grouping": grouping,
                             "group": values[-1], "threshold_name": threshold_name, **result})
    return pd.DataFrame(rows)


def refresh_artifact_inventory(directory):
    """Include later notebook diagnostics while keeping inventory self-exclusion."""
    directory = Path(directory)
    inventory = pd.DataFrame([{"path": str(p.relative_to(directory)), "bytes": p.stat().st_size,
        "sha256": file_sha256(p)} for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "artifact_inventory.csv.gz"])
    write_csv_gz(inventory, directory / "artifact_inventory.csv.gz")
    return inventory


def run_benchmark(data, repo_root, config=RunConfig()):
    """Run smoke or full explicitly. Completed compatible outer chunks are reused."""
    config.validate()
    repo_root = Path(repo_root).resolve()
    directory = repo_root / "results" / "phase3" / config.run_mode / config.run_id
    directory.mkdir(parents=True, exist_ok=True)
    if "xgboost" in config.models:
        check_xgboost()  # Fail explicitly, never substitute another candidate.
    extensions = tuple(m for m in config.models if m in EXTENSION_MODEL_NAMES)
    if extensions:
        from phase3_extensions import check_extension_dependencies
        check_extension_dependencies(extensions)
    ids = (smoke_development_ids(data, max_events=config.smoke_max_events, seed=config.seed)
           if config.run_mode == "smoke" else data.manifest.index[data.manifest.part.eq("dev")])
    ids = assert_development(data, ids)
    identity = {"configuration": asdict(config), "phase2_identity": data.identity,
        "runtime": runtime_versions(), "implementation_sha256": {
            p.name: file_sha256(p) for p in sorted((repo_root / "notebooks/work").glob("phase[23]_*.py"))},
        "development_EVENT_ID_digest": pd.util.hash_pandas_object(pd.Series(ids), index=False).sum().item()}
    notebook = repo_root / "notebooks/work" / config.notebook_name
    if notebook.exists():
        cells = json.loads(notebook.read_text())["cells"]
        identity["notebook_source_sha256"] = hashlib.sha256(json.dumps(
            [(cell["cell_type"], cell["source"]) for cell in cells], ensure_ascii=False).encode()).hexdigest()
    identity = _jsonable(identity)
    if (directory / "identity.json").exists():
        if json.loads((directory / "identity.json").read_text()) != identity:
            raise ValueError("Run identity changed. Choose a new run_id; no existing checkpoint was overwritten.")
    else:
        write_json(directory / "identity.json", identity)
    write_json(directory / "budget.json", fit_budget(config))
    write_json(directory / "config.json", asdict(config))
    write_json(directory / "search_spaces.json", {m: search_space(m, smoke=config.run_mode == "smoke") for m in config.models})
    # Predeclare every actual candidate list before the first outer evaluation.
    write_json(directory / "declared_candidates.json", {
        m: balanced_candidates(m, config) for m in config.models})
    for name, frame in data.integrity.items():
        write_csv_gz(frame.reset_index(), directory / f"integrity_{name}.csv.gz")
    data.manifest.loc[ids].to_csv(directory / "development_membership.csv", index=True)
    write_json(directory / "run_state.json", {"status": "running", "mode": config.run_mode,
        "started_utc": datetime.now(timezone.utc).isoformat(), "holdout_scores": 0, "application_predictions": 0,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()})
    print(json.dumps(fit_budget(config), indent=2), flush=True)
    print(f"Development events: {len(ids):,}; results: {directory}", flush=True)
    tasks = configurations(config)
    start = time.perf_counter()
    for number, task in enumerate(tasks):
        for fold in range(5):
            chunk = directory / "outer" / f"{number:03d}_{task[0]}_{task[1]}_{task[2]}_{task[3]}" / f"fold_{fold}"
            print(f"[{number + 1}/{len(tasks)}] {' / '.join(task)} / fold {fold}: ", end="", flush=True)
            if _checkpoint_valid(chunk):
                print("reused complete checkpoint", flush=True)
                continue
            tick = time.perf_counter()
            _outer_chunk(data, ids, task, fold, config, chunk)
            print(f"completed in {time.perf_counter() - tick:.2f}s", flush=True)
    oof, fold_metrics, selection = _summarize(directory, ids, tasks, config, data)
    with warnings.catch_warnings(record=True) as diagnostic_warnings:
        warnings.simplefilter("always")
        write_csv_gz(diagnostics(oof), directory / "development_diagnostics.csv.gz")
    write_json(directory / "diagnostic_warnings.json", [str(w.message) for w in diagnostic_warnings])
    final_path = None
    if config.run_mode == "full" and config.fit_final_development:
        selected = selection["selected_configuration"]
        final = directory / "final_development"
        final.mkdir(exist_ok=True)
        if not _checkpoint_valid(final):
            inputs = attach_wind_metadata(data.features.loc[ids], data.wind.loc[ids], selected["feature_set"])
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=config.estimator_jobs):
                warnings.simplefilter("always")
                procedure = _fit_training_only(inputs, data.labels.loc[ids], data.metadata.loc[ids, "EPISODE_ID"],
                    selected["model"], selected["feature_set"], selected["variant"], selected["calibration"], config, "final", final)
                persistence = _persist_check(procedure, inputs.iloc[:min(1000, len(inputs))], final, True)
                _export_wind(procedure, final)
            write_json(final / "persistence.json", persistence)
            write_json(final / "warnings.json", _warning_records(caught))
            _complete(final)
        final_path = str(final / "procedure.joblib")
    write_json(directory / "run_state.json", {"status": "smoke completed; no full model selection" if config.run_mode == "smoke" else "full development selection completed",
        "mode": config.run_mode, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds_this_invocation": time.perf_counter() - start,
        "outer_OOF_coverage_verified": True, "events_per_procedure": len(ids),
        "holdout_scores": 0, "application_predictions": 0, "final_procedure": final_path})
    refresh_artifact_inventory(directory)
    return {"directory": directory, "oof": oof, "fold_metrics": fold_metrics, "selection": selection}
