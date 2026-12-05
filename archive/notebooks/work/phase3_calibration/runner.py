"""Resumable, paired isotonic comparison with verified fold-local v1 reuse.

No hyperparameter search, holdout prediction or final development fit exists in
this runner. Each outer task fits one base and shares it across both variants.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase2_features import WIND_EVENTS, feature_columns
from phase2_io import file_sha256, write_csv_gz
from phase2_preprocessing import attach_wind_metadata
from phase3_models import make_pipeline
from phase3_procedure import validate_roles
from phase3_training import _export_wind, _jsonable, _warning_records, runtime_versions, write_json
from phase3_calibration.pair import evaluate_pair, fit_isotonic_pair
from phase3_calibration.reuse import verify_isotonic_reference
from phase3_calibration.roles import select_smoke_ids, split_reserved_roles


MODELS = ("xgboost", "random_forest")
VARIANTS = ("none", "isotonic")
METRICS = ("f2_positive", "recall_positive", "precision_positive", "f1_positive", "AP",
           "ROC_AUC", "brier_score", "log_loss", "balanced_accuracy", "MCC")
CONFUSION = ("TN", "FP", "FN", "TP")


@dataclass(frozen=True)
class IsotonicConfig:
    run_mode: str = "smoke"
    run_id: str = "phase3_v3_isotonic"
    seed: int = 42
    estimator_jobs: int = 2
    smoke_max_events: int = 4000
    smoke_tree_cap: int = 8
    calibration_bins: int = 10
    histogram_bins: int = 20

    def validate(self):
        if self.run_mode not in {"smoke", "full"}:
            raise ValueError("Choose smoke or full explicitly; full never falls back to sampling.")
        if (not isinstance(self.run_id, str) or Path(self.run_id).name != self.run_id
                or not self.run_id.startswith("phase3_v3_isotonic")):
            raise ValueError("Use a separate run_id starting with phase3_v3_isotonic.")
        if self.seed != 42 or type(self.estimator_jobs) is not int or self.estimator_jobs not in (1, 2):
            raise ValueError("Seed 42 and one or two model threads are required; tasks are serial.")
        for value, lower, upper, name in (
            (self.smoke_max_events, 1000, 10000, "smoke_max_events"),
            (self.smoke_tree_cap, 1, 20, "smoke_tree_cap"),
            (self.calibration_bins, 2, 100, "calibration_bins"),
            (self.histogram_bins, 2, 100, "histogram_bins"),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in {lower}..{upper}.")
        return self


def fit_budget(config=IsotonicConfig()):
    config.validate()
    return {"mode": config.run_mode, "models": list(MODELS), "feature_set": "C", "outer_folds": 5,
            "base_classifier_fits": 10, "isotonic_fits": 10, "hyperparameter_searches": 0,
            "threshold_selections": 20, "calibrator_class_weighting": False,
            "concurrent_fits": 1, "model_thread_limit": config.estimator_jobs,
            "final_development_fits": 0, "holdout_predictions": 0, "application_predictions": 0,
            "technical_smoke_only": config.run_mode == "smoke",
            "smoke_tree_cap": config.smoke_tree_cap if config.run_mode == "smoke" else None}


def _digest_json(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _frame_digest(frame):
    ordered = frame.sort_index()
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=True).to_numpy().tobytes()).hexdigest()


def prepare_experiment(data, repo_root, config=IsotonicConfig()):
    """Verify all reuse evidence and roles before a single model can be fitted."""
    config.validate()
    root = Path(repo_root).resolve()
    reference = verify_isotonic_reference(data, root)
    roles = {}
    for fold in range(5):
        historical = reference["folds"]["xgboost"][fold]["roles"]
        other = reference["folds"]["random_forest"][fold]["roles"]
        pd.testing.assert_frame_equal(historical.sort_index(), other.sort_index(), check_dtype=False)
        roles[fold] = split_reserved_roles(data, historical, fold)
    development = data.manifest.index[data.manifest.part.eq("dev")]
    if len(development) != 210620:
        raise ValueError("Expected the complete 210620-event development identity; no adjustment performed.")
    ids = (select_smoke_ids(data, roles, max_events=config.smoke_max_events, seed=config.seed)
           if config.run_mode == "smoke" else development)
    if not ids.is_unique or not data.manifest.loc[ids, "part"].eq("dev").all():
        raise ValueError("Only complete unique development IDs may enter this experiment.")
    for fold in range(5):
        train_ids = ids[data.manifest.loc[ids, "cv_fold"].ne(fold)]
        validation_ids = ids[data.manifest.loc[ids, "cv_fold"].eq(fold)]
        local = roles[fold].loc[train_ids]
        validate_roles(local.procedure_role, data.labels.loc[train_ids], local.EPISODE_ID,
                       calibration="isotonic", tune_threshold=True)
        if set(local.EPISODE_ID) & set(data.metadata.loc[validation_ids, "EPISODE_ID"]):
            raise ValueError(f"Outer fold {fold}: an episode crosses training/validation.")
        if set(data.labels.loc[validation_ids].unique()) != {0, 1}:
            raise ValueError(f"Outer fold {fold}: both validation classes are required.")
        if config.run_mode == "full":
            actual = train_ids[local.procedure_role.eq("base")]
            original = historical_base_ids(reference, fold)
            if set(actual) != set(original):
                raise ValueError(f"Outer fold {fold}: full base membership changed.")
    return {"reference": reference, "roles": roles, "ids": ids, "repo_root": root,
            "role_identity": {str(f): _frame_digest(r) for f, r in roles.items()},
            "development_digest": _frame_digest(data.manifest.loc[ids, ["part", "cv_fold"]])}


def historical_base_ids(reference, fold):
    rows = reference["folds"]["xgboost"][fold]["roles"]
    return rows.index[rows.procedure_role.eq("base")]


def _identity(data, root, config, prepared):
    files = sorted((root / "notebooks/work").glob("phase[23]_*.py"))
    files += sorted((root / "notebooks/work/phase3_calibration").glob("*.py"))
    identity = {"configuration": asdict(config), "phase2_identity": data.identity,
                "runtime": runtime_versions(), "reference_identity": prepared["reference"]["identity"],
                "implementation_sha256": {str(p.relative_to(root)): file_sha256(p) for p in files},
                "role_identity": prepared["role_identity"], "development_digest": prepared["development_digest"],
                "protocol": "v1 base unchanged; only old threshold split with SGKF2/43000+fold; shared frozen base; unweighted isotonic; separate F2 cutoffs"}
    notebook = root / "notebooks/work/03c_isotonic_calibration.ipynb"
    if notebook.exists():
        cells = json.loads(notebook.read_text())["cells"]
        identity["notebook_source_sha256"] = _digest_json([(c["cell_type"], c["source"]) for c in cells])
    return _jsonable(identity)


def _checkpoint_valid(directory, identity_digest, model, fold):
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved.get("identity_sha256") != identity_digest or saved.get("task") != {"model": model, "outer_fold": fold, "feature_set": "C"}:
        raise ValueError(f"Incompatible paired checkpoint: {directory}; nothing was refitted or copied.")
    required = {"pair.joblib", "fit.json", "parameters.json", "parameter_provenance.json", "metrics.csv.gz",
                "oof.csv.gz", "calibration_curves.csv.gz", "probability_distributions.csv.gz",
                "roles.csv.gz", "persistence.json", "warnings.json", "wind_donors.csv.gz", "runtime.json"}
    if not required.issubset(saved.get("sha256", {})):
        raise ValueError(f"Incomplete paired checkpoint manifest: {directory}")
    for name, expected in saved["sha256"].items():
        path = directory / name
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Corrupt paired checkpoint: {path}")
    return True


def _complete(directory, identity_digest, model, fold):
    write_json(directory / "complete.json", {"identity_sha256": identity_digest,
        "task": {"model": model, "outer_fold": fold, "feature_set": "C"},
        "sha256": {p.name: file_sha256(p) for p in sorted(directory.iterdir())
                   if p.is_file() and p.name != "complete.json"}})


def _all_roles(data, prepared, fold):
    ids = prepared["ids"]
    table = data.metadata.loc[ids, ["EPISODE_ID"]].copy()
    table["historical_role"] = "outer_validation"
    table["procedure_role"] = "outer_validation"
    training = ids[data.manifest.loc[ids, "cv_fold"].ne(fold)]
    table.loc[training, ["historical_role", "procedure_role"]] = prepared["roles"][fold].loc[
        training, ["historical_role", "procedure_role"]]
    table["outer_fold"] = fold
    return table


def _save_pair(pair, X_probe, directory):
    """Store small equality probes, allowing the large original model to be freed."""
    path = directory / "pair.joblib"
    temporary = directory / "pair.joblib.tmp"
    before = pair.score_variants(X_probe)
    expected = {"probability": {v: before[v]["probability"].copy() for v in VARIANTS},
                "thresholds": dict(pair.thresholds_)}
    joblib.dump(pair, temporary, compress=3)
    temporary.replace(path)
    return expected


def _check_saved_pair(expected, X_probe, directory):
    restored = joblib.load(directory / "pair.joblib")
    after = restored.score_variants(X_probe)
    assert restored.variants_["none"].base_estimator_ is restored.base_estimator_
    assert restored.variants_["isotonic"].base_estimator_ is restored.base_estimator_
    for variant in VARIANTS:
        np.testing.assert_array_equal(expected["probability"][variant], after[variant]["probability"])
        prediction = (expected["probability"][variant] >= expected["thresholds"][variant]).astype("int8")
        np.testing.assert_array_equal(prediction, restored.predict(X_probe, variant))
        if expected["thresholds"][variant] != restored.thresholds_[variant]:
            raise AssertionError("Persistence changed a learned threshold.")
    return {"identical_probabilities_decisions_and_thresholds": True,
            "shared_base_identity_after_reload": True, "probe_events": len(X_probe)}


def _fit_chunk(data, prepared, model, fold, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ids = prepared["ids"]
    roles = _all_roles(data, prepared, fold)
    write_csv_gz(roles.reset_index(), directory / "roles.csv.gz")
    train_ids = roles.index[roles.procedure_role.ne("outer_validation")]
    validation_ids = roles.index[roles.procedure_role.eq("outer_validation")]
    inputs = attach_wind_metadata(data.features.loc[ids], data.wind.loc[ids], "C")
    source = prepared["reference"]["folds"][model][fold]
    params = dict(source["best_params"])
    overrides = {}
    if config.run_mode == "smoke":
        overrides["model__n_estimators"] = min(params["model__n_estimators"], config.smoke_tree_cap)
        params.update(overrides)
    write_json(directory / "parameters.json", {"historical_fold_best_params": source["best_params"],
        "applied_params": params, "technical_smoke_overrides": overrides,
        "estimator_jobs": config.estimator_jobs, "new_hyperparameter_search": False})
    write_json(directory / "parameter_provenance.json", source["provenance"])
    template = make_pipeline(model, "C", seed=42, estimator_jobs=config.estimator_jobs,
                             training_context=f"isotonic/{model}/fold_{fold}/base").set_params(**params)
    local_roles = roles.loc[train_ids, "procedure_role"]
    base_ids = train_ids[local_roles.eq("base")]
    if config.run_mode == "full" and set(base_ids) != set(historical_base_ids(prepared["reference"], fold)):
        raise ValueError("Full base fit differs from its approved historical membership.")
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=config.estimator_jobs):
        warnings.simplefilter("always")
        pair = fit_isotonic_pair(template, inputs.loc[train_ids], data.labels.loc[train_ids],
            data.metadata.loc[train_ids, "EPISODE_ID"], local_roles,
            min_calibration_events=50 if config.run_mode == "smoke" else 1000,
            min_calibration_class=5 if config.run_mode == "smoke" else 50)
        assert pair.variants_["none"].base_estimator_ is pair.variants_["isotonic"].base_estimator_
        if config.run_mode == "full":
            reference_chunk = prepared["repo_root"] / source["provenance"]["source_directory"]
            old_fit = json.loads((reference_chunk / "fit.json").read_text())
            counts = data.labels.loc[base_ids].value_counts().sort_index().to_dict()
            if {str(k): int(v) for k, v in counts.items()} != old_fit["actual_base_class_counts"]:
                raise ValueError("Full base class counts differ from the approved original fit.")
            names = pair.base_estimator_.named_steps["preprocess"].named_steps["columns"].get_feature_names_out()
            historical_names = pd.read_csv(reference_chunk / "model_features.csv").transformed_feature.to_numpy()
            np.testing.assert_array_equal(names, historical_names)
        metrics, curves, distributions = evaluate_pair(pair, inputs.loc[validation_ids], data.labels.loc[validation_ids],
            calibration_bins=config.calibration_bins, histogram_bins=config.histogram_bins)
        for table in (metrics, curves, distributions):
            table["model"], table["feature_set"], table["outer_fold"] = model, "C", fold
        write_csv_gz(metrics, directory / "metrics.csv.gz")
        write_csv_gz(curves, directory / "calibration_curves.csv.gz")
        write_csv_gz(distributions, directory / "probability_distributions.csv.gz")
        bundles = pair.score_variants(inputs.loc[validation_ids])
        oof = pd.concat([pd.DataFrame({"EVENT_ID": validation_ids,
            "EPISODE_ID": data.metadata.loc[validation_ids, "EPISODE_ID"].to_numpy(),
            "y_true": data.labels.loc[validation_ids].to_numpy(), "model": model, "feature_set": "C",
            "outer_fold": fold, "calibration": variant, "raw_probability": bundles[variant]["raw_score"],
            "probability": bundles[variant]["probability"], "score_kind": "probability",
            "standard_threshold": 0.5, "threshold": pair.thresholds_[variant],
            "prediction_standard": (bundles[variant]["probability"] >= 0.5).astype("int8"),
            "prediction": (bundles[variant]["probability"] >= pair.thresholds_[variant]).astype("int8")})
            for variant in VARIANTS], ignore_index=True)
        write_csv_gz(oof, directory / "oof.csv.gz")
        _export_wind(pair, directory)
        donors = inputs.loc[base_ids]
        donor_mask = donors.EVENT_TYPE.isin(WIND_EVENTS) & donors.__WIND_MAGNITUDE_TYPE.isin(["MG", "MS"])
        write_csv_gz(donors.loc[donor_mask, ["EVENT_TYPE", "__WIND_MAGNITUDE_TYPE", "WIND_KT"]].reset_index(),
                     directory / "wind_donor_events.csv.gz")
        classifier = pair.base_estimator_.named_steps["model"]
        class_counts = data.labels.loc[base_ids].value_counts().sort_index().to_dict()
        write_json(directory / "fit.json", {"pair": pair.fit_summary_, "actual_base_class_counts": class_counts,
            "effective_scale_pos_weight": getattr(classifier, "scale_pos_weight_", None),
            "base_class_weight": getattr(classifier, "class_weight", getattr(classifier, "weight_mode", None)),
            "historical_full_base_events": len(historical_base_ids(prepared["reference"], fold)),
            "actual_base_events": len(base_ids), "feature_columns": feature_columns("C")})
        probe = inputs.loc[validation_ids[:min(256, len(validation_ids))]]
        fit_summary = dict(pair.fit_summary_)
        expected = _save_pair(pair, probe, directory)
        # The retained pair can contain a large forest. Reload only after the
        # original pair and classifier references have been released.
        del pair, classifier
        gc.collect()
        persistence = _check_saved_pair(expected, probe, directory)
    write_json(directory / "persistence.json", persistence)
    write_json(directory / "warnings.json", _warning_records(caught))
    write_json(directory / "runtime.json", {"seconds": time.perf_counter() - started,
        "base_fit_seconds": fit_summary["base_fit_seconds"],
        "isotonic_fit_seconds": fit_summary["isotonic_fit_seconds"],
        "base_classifier_fits": 1, "isotonic_fits": 1})


def validate_oof(oof, data, ids):
    keys = ["model", "feature_set", "calibration"]
    if oof.duplicated(keys + ["EVENT_ID"]).any() or len(oof) != len(ids) * 4:
        raise ValueError("Duplicate or incomplete paired OOF coverage.")
    tasks = set()
    for (model, feature_set, calibration), table in oof.groupby(keys):
        tasks.add((model, feature_set, calibration))
        if set(table.EVENT_ID) != set(ids) or set(table.outer_fold) != set(range(5)):
            raise ValueError("A paired procedure lacks one prediction per development event.")
    if tasks != {(m, "C", v) for m in MODELS for v in VARIANTS}:
        raise ValueError("Unexpected paired OOF procedure.")
    if not np.array_equal(oof.outer_fold, data.manifest.loc[oof.EVENT_ID, "cv_fold"]):
        raise ValueError("OOF fold identity changed.")
    if not np.array_equal(oof.y_true, data.labels.loc[oof.EVENT_ID]):
        raise ValueError("OOF EVENT_ID/target identity changed.")
    if not np.isfinite(oof.probability).all() or not oof.probability.between(0, 1).all():
        raise ValueError("Invalid OOF probabilities.")
    return True


def aggregate_metrics(metrics):
    keys = ["model", "feature_set", "calibration", "threshold_name"]
    means = metrics.groupby(keys)[list(METRICS)].mean()
    counts = metrics.groupby(keys)[list(CONFUSION)].sum().rename(columns=lambda c: c + "_sum")
    descriptive = metrics.groupby(keys).agg(outer_folds=("outer_fold", "nunique"),
        events_mean=("events", "mean"), events_sum=("events", "sum"), threshold_mean=("threshold", "mean"))
    summary = means.join(counts).join(descriptive).reset_index()
    summary["aggregation"] = "unweighted fold means; confusion counts explicitly summed"
    paired_keys = ["model", "feature_set", "outer_fold", "threshold_name"]
    none = metrics.loc[metrics.calibration.eq("none")].set_index(paired_keys)
    isotonic = metrics.loc[metrics.calibration.eq("isotonic")].set_index(paired_keys)
    if none.index.has_duplicates or isotonic.index.has_duplicates or set(none.index) != set(isotonic.index):
        raise ValueError("Paired metrics need exactly matching model/fold/threshold rows.")
    differences = pd.DataFrame(index=none.index)
    for metric in METRICS:
        differences[metric + "_isotonic_minus_none"] = isotonic[metric] - none[metric]
    differences = differences.reset_index()
    mean_differences = differences.groupby(["model", "feature_set", "threshold_name"])[
        [m + "_isotonic_minus_none" for m in METRICS]].mean().reset_index()
    mean_differences["aggregation"] = "unweighted mean of five paired fold differences"
    return summary, differences, mean_differences


def _summarize(directory, data, ids):
    collected = {"metrics": [], "oof": [], "calibration_curves": [], "probability_distributions": []}
    times = []
    for model in MODELS:
        for fold in range(5):
            chunk = directory / "outer" / model / f"fold_{fold}"
            for name in collected:
                collected[name].append(pd.read_csv(chunk / f"{name}.csv.gz"))
            times.append({"model": model, "outer_fold": fold, **json.loads((chunk / "runtime.json").read_text())})
    tables = {k: pd.concat(v, ignore_index=True) for k, v in collected.items()}
    validate_oof(tables["oof"], data, ids)
    metric_keys = ["model", "feature_set", "outer_fold", "calibration", "threshold_name"]
    if tables["metrics"].duplicated(metric_keys).any() or len(tables["metrics"]) != 40:
        raise ValueError("Expected 40 distinct paired fold/threshold metric rows.")
    summary, paired, paired_summary = aggregate_metrics(tables["metrics"])
    for name, table in tables.items():
        write_csv_gz(table, directory / ("outer_oof.csv.gz" if name == "oof" else f"{name}.csv.gz"))
    write_csv_gz(summary, directory / "comparison.csv.gz")
    write_csv_gz(paired, directory / "paired_differences.csv.gz")
    write_csv_gz(paired_summary, directory / "paired_difference_means.csv.gz")
    write_csv_gz(pd.DataFrame(times), directory / "runtimes.csv.gz")
    write_csv_gz(tables["metrics"][[*metric_keys, "threshold"]], directory / "thresholds.csv.gz")
    return {"directory": directory, "oof": tables["oof"], "metrics": tables["metrics"],
            "comparison": summary, "paired_differences": paired, "paired_difference_means": paired_summary,
            "calibration_curves": tables["calibration_curves"], "probability_distributions": tables["probability_distributions"]}


def refresh_inventory(directory):
    directory = Path(directory)
    inventory = pd.DataFrame([{"path": str(p.relative_to(directory)), "bytes": p.stat().st_size,
        "sha256": file_sha256(p)} for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "artifact_inventory.csv.gz"])
    write_csv_gz(inventory, directory / "artifact_inventory.csv.gz")
    return inventory


def run_isotonic_comparison(data, repo_root, config=IsotonicConfig(), prepared=None):
    """Execute only verified paired tasks. Compatible completed tasks resume."""
    config.validate()
    root = Path(repo_root).resolve()
    print("Declared paired fit budget:", json.dumps(fit_budget(config)), flush=True)
    # Always recheck reference/source identity; never trust caller-supplied
    # cached evidence after a file/configuration/environment change.
    verified = prepare_experiment(data, root, config)
    if prepared is not None and (prepared["role_identity"] != verified["role_identity"]
                                 or prepared["development_digest"] != verified["development_digest"]):
        raise ValueError("Prepared roles/development identities changed before execution.")
    prepared = verified
    identity = _identity(data, root, config, prepared)
    identity_digest = _digest_json(identity)
    directory = root / "results/phase3" / config.run_mode / config.run_id
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Paired run identity changed. Use a new run_id; existing checkpoints were not adopted.")
    if not identity_path.exists():
        write_json(identity_path, identity)
    write_json(directory / "config.json", asdict(config))
    write_json(directory / "budget.json", fit_budget(config))
    write_json(directory / "reference_reuse.json", prepared["reference"]["evidence"])
    data.manifest.loc[prepared["ids"]].to_csv(directory / "development_membership.csv", index=True)
    role_dir = directory / "roles"
    role_dir.mkdir(exist_ok=True)
    for fold in range(5):
        write_csv_gz(_all_roles(data, prepared, fold).reset_index(), role_dir / f"fold_{fold}.csv.gz")
    write_json(directory / "run_state.json", {"status": "running paired comparison", "mode": config.run_mode,
        "started_utc": datetime.now(timezone.utc).isoformat(), "holdout_predictions": 0, "application_predictions": 0})
    started = time.perf_counter()
    fitted = 0
    for model in MODELS:
        for fold in range(5):
            chunk = directory / "outer" / model / f"fold_{fold}"
            print(f"{model}/C/fold {fold}: ", end="", flush=True)
            if _checkpoint_valid(chunk, identity_digest, model, fold):
                print("reused complete shared-base pair", flush=True)
                continue
            tick = time.perf_counter()
            _fit_chunk(data, prepared, model, fold, config, chunk)
            _complete(chunk, identity_digest, model, fold)
            fitted += 1
            print(f"one base + one isotonic completed in {time.perf_counter() - tick:.2f}s", flush=True)
            gc.collect()
    result = _summarize(directory, data, prepared["ids"])
    write_json(directory / "interpretation.json", {
        "status": "technical smoke; no scientific comparison" if config.run_mode == "smoke" else "targeted paired development comparison completed",
        "primary_classification_metric": "F2 of class 1; probability quality assessed separately",
        "historical_reference": "phase3_v1 scores are historical only: its 20% threshold role differs from this 10% threshold control. No benchmark results are merged.",
        "Brier_caveat": "Brier reflects reliability, resolution and uncertainty; it is not a pure calibration measure.",
        "ranking_caveat": "Isotonic can create ties and thereby change AP and ROC-AUC.",
        "final_development_model": None, "holdout_predictions": 0, "application_predictions": 0})
    write_json(directory / "run_state.json", {"status": "paired smoke completed" if config.run_mode == "smoke" else "paired development comparison completed",
        "mode": config.run_mode, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds_this_invocation": time.perf_counter() - started, "base_fits_this_invocation": fitted,
        "isotonic_fits_this_invocation": fitted, "completed_outer_pairs": 10,
        "events_per_variant": len(prepared["ids"]), "OOF_coverage_verified": True,
        "hyperparameter_searches": 0, "holdout_predictions": 0, "application_predictions": 0,
        "final_development_model": None})
    refresh_inventory(directory)
    return result
