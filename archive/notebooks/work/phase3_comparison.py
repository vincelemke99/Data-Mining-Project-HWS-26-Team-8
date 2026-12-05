"""Read-only compatibility checks and development-only cross-run comparisons.

The completed reference run is immutable. A comparison writes only into an
already completed, separate extension run; it never selects/refits a model or
reads holdout/application predictions. New module hashes are deliberately not
required to equal the older run's complete implementation dictionary.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_features import feature_columns
from phase2_io import file_sha256, write_csv_gz


EXPECTED_DEVELOPMENT_EVENTS = 210620
BASELINES = ("dummy", "always_positive", "event_type")
TASK_KEYS = ["model", "feature_set", "variant", "calibration"]
FOLD_KEYS = TASK_KEYS + ["outer_fold", "threshold_name"]
METRICS = ["precision_positive", "recall_positive", "f1_positive", "f2_positive",
           "AP", "ROC_AUC", "balanced_accuracy", "MCC", "brier_score", "log_loss"]
CONFUSION = ["TN", "FP", "FN", "TP"]
PROTOCOL = {"run_mode": "full", "seed": 42, "inner_folds": 3, "n_iter": 12,
            "feature_sets": ["A", "B", "C"], "calibrations": ["none"],
            "tune_threshold": True, "selection_metric": "f2", "ablations": [],
            "search_jobs": 1}
THRESHOLD_RULE = "score >= threshold; metric ties choose highest threshold"


def _json(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _function_digest(path, names):
    tree = ast.parse(Path(path).read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    _require(set(names).issubset(functions), f"Missing protocol functions in {path}")
    return {name: hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
            for name in names}


def _tasks(config):
    tasks = [(m, "A", "base", "none") for m in BASELINES] if config.get("include_baselines", True) else []
    tasks += [(m, s, "base", "none") for m in config["models"] for s in config["feature_sets"]]
    _require(len(tasks) == len(set(tasks)), "Duplicate declared procedure configurations")
    return tasks


def _check_inventory(directory):
    inventory = pd.read_csv(directory / "artifact_inventory.csv.gz")
    _require({"path", "sha256"}.issubset(inventory), "Missing artifact-inventory columns")
    _require(not inventory.path.duplicated().any(), "Duplicate artifact-inventory paths")
    hashes = inventory.set_index("path").sha256.to_dict()
    required = {"identity.json", "config.json", "run_state.json", "budget.json",
                "development_membership.csv", "outer_fold_metrics.csv.gz", "outer_oof.csv.gz"}
    _require(required.issubset(hashes), "Completed run has an incomplete artifact inventory")
    for relative, expected in hashes.items():
        path = (directory / relative).resolve()
        _require(path.is_relative_to(directory), f"Artifact escapes its run directory: {relative}")
        _require(path.is_file() and file_sha256(path) == expected, f"Completed artifact hash mismatch: {path}")
    return hashes


def _check_sources(root, identity, *, reference):
    snapshot = root / "results/phase3/source_snapshots/phase3_v1"
    manifest = _json(snapshot / "manifest.json")
    recorded = identity["implementation_sha256"]
    if reference:
        for name in ("phase3_data.py", "phase3_models.py", "phase3_procedure.py", "phase3_training.py"):
            digest = file_sha256(snapshot / name)
            row = manifest[name]
            _require(digest == row["sha256"] == row["phase3_v1_recorded_sha256"] == recorded.get(name),
                     f"Reference source snapshot does not match recorded execution: {name}")
            _require(row["matches_recorded_run"] is True, f"Unverified source snapshot: {name}")
    procedure_hash = file_sha256(snapshot / "phase3_procedure.py")
    _require(file_sha256(root / "notebooks/work/phase3_procedure.py") == procedure_hash,
             "Current metric/calibration/threshold implementation differs from the reference snapshot")
    _require(recorded.get("phase3_procedure.py") == procedure_hash,
             "Run used a different metric/calibration/threshold implementation")
    critical = ("_assignments", "search_metric")
    saved_functions = _function_digest(snapshot / "phase3_training.py", critical)
    current_functions = _function_digest(root / "notebooks/work/phase3_training.py", critical)
    _require(saved_functions == current_functions, "Current grouped-role/inner-fold/scoring protocol differs from reference")
    if not reference:
        # An extension is verified against the implementation that is about to
        # be used for comparison. Additional module keys are intentionally fine.
        _require(recorded.get("phase3_training.py") == file_sha256(root / "notebooks/work/phase3_training.py"),
                 "Extension runner source differs from its recorded implementation")
    return {"procedure_sha256": procedure_hash, "critical_training_function_sha256": saved_functions,
            "reference_snapshot_manifest_sha256": file_sha256(snapshot / "manifest.json")}


def _read_keyed(path, required):
    frame = pd.read_csv(path)
    _require(set(required).issubset(frame), f"Missing columns in {path}: {set(required) - set(frame)}")
    _require(frame.EVENT_ID.notna().all() and frame.EVENT_ID.is_unique, f"EVENT_ID must be unique and complete: {path}")
    return frame.set_index("EVENT_ID")


def _frame_identity(frame):
    """Canonical ID-based identity, independent of CSV row ordering."""
    values = pd.util.hash_pandas_object(frame.sort_index(), index=True).to_numpy(dtype="uint64")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _validate_assignments(directory, data, membership, fold, fit):
    train_ids = membership.index[membership.cv_fold.ne(fold)]
    roles = _read_keyed(directory / "procedure_roles.csv", ["EVENT_ID", "EPISODE_ID", "procedure_role"])
    _require(set(roles.index) == set(train_ids), "Procedure roles do not cover exactly the outer training events")
    _require(roles.EPISODE_ID.eq(data.metadata.loc[roles.index, "EPISODE_ID"]).all(), "Role EPISODE_ID identity mismatch")
    _require(set(roles.procedure_role) == {"base", "threshold"}, "Expected disjoint base/threshold roles for none calibration")
    _require(roles.groupby("EPISODE_ID").procedure_role.nunique().eq(1).all(), "Episodes cross procedure roles")
    for name in ["base", "threshold"]:
        local = roles.index[roles.procedure_role.eq(name)]
        _require(set(data.labels.loc[local].unique()) == {0, 1}, f"Single-class procedure role: {name}")
    _require(roles.procedure_role.value_counts().to_dict() == fit["procedure"]["role_events"], "Recorded procedure-role counts differ")
    inner = _read_keyed(directory / "inner_folds.csv", ["EVENT_ID", "EPISODE_ID", "inner_fold"])
    base_ids = roles.index[roles.procedure_role.eq("base")]
    _require(set(inner.index) == set(base_ids), "Inner folds do not cover exactly the base role")
    _require(inner.EPISODE_ID.eq(data.metadata.loc[inner.index, "EPISODE_ID"]).all(), "Inner EPISODE_ID identity mismatch")
    _require(set(inner.inner_fold) == {0, 1, 2}, "Three saved local inner folds are required")
    _require(inner.groupby("EPISODE_ID").inner_fold.nunique().eq(1).all(), "Episodes cross inner folds")
    for number in range(3):
        for mask in [inner.inner_fold.eq(number), inner.inner_fold.ne(number)]:
            _require(set(data.labels.loc[inner.index[mask]].unique()) == {0, 1}, "Single-class inner fold role")
    return _frame_identity(roles[["EPISODE_ID", "procedure_role"]]), _frame_identity(inner[["EPISODE_ID", "inner_fold"]])


def _validate_oof_file(path, data, membership, tasks, *, fold=None):
    """Stream OOF identities, avoiding a combined multi-million-row matrix."""
    expected = membership.index
    positions = {task: np.zeros(len(expected), dtype=np.int8) for task in tasks}
    usecols = TASK_KEYS + ["EVENT_ID", "outer_fold", "y_true"]
    for frame in pd.read_csv(path, usecols=usecols, chunksize=100000):
        _require(frame.EVENT_ID.notna().all(), f"Missing OOF EVENT_ID: {path}")
        for task, table in frame.groupby(TASK_KEYS, sort=False, dropna=False):
            _require(task in positions, f"Undeclared OOF procedure: {task}")
            indexer = expected.get_indexer(table.EVENT_ID)
            _require((indexer >= 0).all(), "OOF contains holdout/application/unknown EVENT_IDs")
            _require(not table.EVENT_ID.duplicated().any() and not positions[task][indexer].any(), "Duplicate outer OOF EVENT_ID")
            _require(np.array_equal(table.outer_fold.to_numpy(), membership.loc[table.EVENT_ID, "cv_fold"].to_numpy()), "OOF fold identity mismatch")
            _require(np.array_equal(table.y_true.to_numpy(), data.labels.loc[table.EVENT_ID].to_numpy()), "OOF target identity mismatch")
            if fold is not None:
                _require(table.outer_fold.eq(fold).all(), "Chunk contains another outer fold")
            positions[task][indexer] += 1
    mask = np.ones(len(expected), dtype=bool) if fold is None else membership.cv_fold.eq(fold).to_numpy()
    for coverage in positions.values():
        _require(np.array_equal(coverage, mask.astype("int8")), "Incomplete per-procedure outer OOF coverage")


def _verify_completed_run(data, root, directory, *, reference):
    root, directory = Path(root).resolve(), Path(directory).resolve()
    _require(directory.is_relative_to(root / "results/phase3/full"), "Comparison requires an isolated Phase-3 full-run directory")
    identity, state = _json(directory / "identity.json"), _json(directory / "run_state.json")
    config, budget = identity["configuration"], _json(directory / "budget.json")
    _require(_json(directory / "config.json") == config, "Configuration export differs from run identity")
    for name, value in PROTOCOL.items():
        _require(config.get(name) == value, f"Incompatible declared comparison protocol: {name}")
    _require(config.get("estimator_jobs") in {1, 2}, "Unsupported estimator thread budget")
    if reference:
        _require(config.get("include_baselines", True), "Reference baseline configurations are missing")
        _require(config["models"] == ["decision_tree", "linear_svc", "random_forest", "xgboost"], "Unexpected reference model families")
    else:
        _require(config.get("include_baselines") is False, "Extension must not repeat existing baselines")
        _require(config.get("fit_final_development") is False, "Extension comparison must not create another final development model")
    _require(state.get("mode") == "full" and state.get("status") == "full development selection completed", "Full run has not completed")
    _require(state.get("outer_OOF_coverage_verified") is True, "Run did not complete its outer OOF validation")
    _require(state.get("holdout_scores") == 0 and state.get("application_predictions") == 0, "Holdout/application results are excluded from this comparison")
    _require(identity["phase2_identity"] == data.identity, "Run Phase-2 inputs/splits/feature policy differ from current validated data")
    protocol_sources = _check_sources(root, identity, reference=reference)
    hashes = _check_inventory(directory)
    membership = _read_keyed(directory / "development_membership.csv", ["EVENT_ID", "part", "cv_fold"])
    development = data.manifest.index[data.manifest.part.eq("dev")]
    _require(len(development) == EXPECTED_DEVELOPMENT_EVENTS, "Current development population differs from the declared 210620 events")
    _require(state.get("events_per_procedure") == len(development) == len(membership), "Run event count differs from complete development")
    _require(set(membership.index) == set(development) and membership.part.eq("dev").all(), "Development membership differs from current Phase-2 manifest")
    _require(membership.cv_fold.eq(data.manifest.loc[membership.index, "cv_fold"]).all(), "Saved outer-fold assignments differ from Phase 2")
    for fold in range(5):
        tr, va = membership.index[membership.cv_fold.ne(fold)], membership.index[membership.cv_fold.eq(fold)]
        _require(not set(data.metadata.loc[tr, "EPISODE_ID"]) & set(data.metadata.loc[va, "EPISODE_ID"]), "Episodes cross outer folds")
        _require(set(data.labels.loc[tr].unique()) == set(data.labels.loc[va].unique()) == {0, 1}, "Both classes are required in every outer role")
    tasks = _tasks(config)
    _require(budget.get("outer_folds") == 5 and budget.get("inner_folds") == 3 and budget.get("candidates_per_search") == 12,
             "Budget differs from five outer / three inner / twelve candidates")
    _require(budget.get("procedure_configurations") == len(tasks), "Budget procedure count differs from configuration")
    metrics = pd.read_csv(directory / "outer_fold_metrics.csv.gz")
    required = set(FOLD_KEYS + METRICS + CONFUSION + ["events", "threshold"])
    _require(required.issubset(metrics), f"Missing fold metrics: {required - set(metrics)}")
    _require(not metrics.duplicated(FOLD_KEYS).any(), "Duplicate fold metric configurations")
    expected_keys = {(*task, fold, threshold) for task in tasks for fold in range(5) for threshold in ["standard", "training_selected"]}
    _require(set(metrics[FOLD_KEYS].itertuples(index=False, name=None)) == expected_keys, "Incomplete/undeclared fold-metric coverage")
    _require(metrics[CONFUSION].sum(axis=1).eq(metrics.events).all(), "Confusion counts do not reconcile with event counts")
    runtime_rows, assignment_hashes, inner_hashes = [], {}, {}
    assignment_identities, inner_identities = {}, {}
    for number, task in enumerate(tasks):
        for fold in range(5):
            chunk = directory / "outer" / f"{number:03d}_{task[0]}_{task[1]}_{task[2]}_{task[3]}" / f"fold_{fold}"
            marker = _json(chunk / "complete.json")["sha256"]
            needed = {"fit.json", "runtime.json", "procedure_roles.csv", "inner_folds.csv", "oof.csv.gz", "metrics.csv.gz", "search_results.csv.gz"}
            _require(needed.issubset(marker), "Incomplete outer-fold checkpoint manifest")
            for name, digest in marker.items():
                relative = str((chunk / name).relative_to(directory))
                _require(hashes.get(relative) == digest, f"Checkpoint/inventory identity mismatch: {relative}")
            fit, runtime = _json(chunk / "fit.json"), _json(chunk / "runtime.json")
            _require(fit.get("role_seed") == 4200 + fold and fit.get("inner_seed") == 42000 + fold, "Incompatible role/inner-fold seeds")
            procedure = fit["procedure"]
            _require(procedure.get("selection_metric") == "f2" and procedure.get("calibration") == "none"
                     and procedure.get("threshold_rule") == THRESHOLD_RULE
                     and procedure.get("base_refitted_after_calibration") is False, "Incompatible fitted decision procedure")
            expected_features = [] if task[0] in BASELINES else feature_columns(task[1])
            if task[0] == "event_type":
                expected_features = ["EVENT_TYPE"]
            _require(fit["raw_model_features"] == expected_features, "Fitted feature allowlist differs from Phase 2")
            local_hash = marker["procedure_roles.csv"]
            if fold not in assignment_hashes:
                role_identity, inner_identity = _validate_assignments(chunk, data, membership, fold, fit)
                assignment_hashes[fold] = local_hash
                inner_hashes[fold] = marker["inner_folds.csv"]
                assignment_identities[fold], inner_identities[fold] = role_identity, inner_identity
            elif assignment_hashes[fold] != local_hash or inner_hashes[fold] != marker["inner_folds.csv"]:
                role_identity, inner_identity = _validate_assignments(chunk, data, membership, fold, fit)
                _require(assignment_identities[fold] == role_identity and inner_identities[fold] == inner_identity,
                         "Procedure/inner assignments differ across model/set configurations")
            table = pd.read_csv(chunk / "metrics.csv.gz").sort_values("threshold_name").reset_index(drop=True)
            mask = metrics.outer_fold.eq(fold)
            for key, value in zip(TASK_KEYS, task):
                mask &= metrics[key].eq(value)
            outer = metrics.loc[mask, table.columns].sort_values("threshold_name").reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(table, outer, check_dtype=False, rtol=1e-12, atol=1e-12)
            except AssertionError as error:
                raise ValueError("Aggregate fold metrics differ from retained outer chunk") from error
            _require(table.events.eq(int(membership.cv_fold.eq(fold).sum())).all(), "Fold metric event count differs from stored validation partition")
            candidates = pd.read_csv(chunk / "search_results.csv.gz")
            _require(len(candidates) == (0 if task[0] in BASELINES else 12), "Actual search candidate count differs from declared budget")
            durations = {"runtime_seconds": runtime["seconds"], "training_seconds": fit["training_seconds"], "search_seconds": fit["search_seconds"]}
            _require(all(np.isfinite(v) and v >= 0 for v in durations.values()), "Invalid actual runtime export")
            runtime_rows.append(dict(zip(TASK_KEYS, task)) | {"outer_fold": fold, **durations})
    _validate_oof_file(directory / "outer_oof.csv.gz", data, membership, tasks)
    metrics["source_run"] = config["run_id"]
    runtimes = pd.DataFrame(runtime_rows).assign(source_run=config["run_id"])
    evidence = {"source_run": config["run_id"], "directory": str(directory.relative_to(root)),
                "status": state["status"], "events_per_procedure": len(development),
                "procedure_configurations": len(tasks), "outer_folds": 5, "inner_folds": 3,
                "search_candidates": 12, "protocol": PROTOCOL, "source_protocol": protocol_sources,
                "identity_sha256": hashes["identity.json"], "membership_sha256": hashes["development_membership.csv"],
                "membership_identity_sha256": _frame_identity(membership[["part", "cv_fold"]]),
                "artifact_inventory_sha256": file_sha256(directory / "artifact_inventory.csv.gz"),
                "procedure_role_sha256": {str(k): v for k, v in assignment_hashes.items()},
                "inner_fold_sha256": {str(k): v for k, v in inner_hashes.items()},
                "procedure_role_identity_sha256": {str(k): v for k, v in assignment_identities.items()},
                "inner_fold_identity_sha256": {str(k): v for k, v in inner_identities.items()},
                "holdout_scores": 0, "application_predictions": 0,
                "OOF_EVENT_ID_label_fold_coverage_verified": True,
                "input_split_feature_policy_identity_verified": True,
                "configuration": config, "runtime_packages": identity["runtime"]["packages"]}
    return evidence, metrics, runtimes


def verify_reference_run(data, repo_root, reference_dir=None):
    """Verify the immutable completed reference without changing any artifact."""
    root = Path(repo_root).resolve()
    directory = root / "results/phase3/full/phase3_v1" if reference_dir is None else Path(reference_dir)
    evidence, _, _ = _verify_completed_run(data, root, directory, reference=True)
    return evidence


def _summarize(metrics, runtimes):
    keys = ["source_run"] + TASK_KEYS + ["threshold_name"]
    means = metrics.groupby(keys, sort=True, dropna=False)[METRICS].mean()
    counts = metrics.groupby(keys, sort=True, dropna=False)[CONFUSION].sum().rename(columns=lambda c: c + "_sum")
    descriptive = metrics.groupby(keys, sort=True, dropna=False).agg(
        events_mean=("events", "mean"), events_sum=("events", "sum"), threshold_mean=("threshold", "mean"),
        outer_folds=("outer_fold", "nunique"))
    result = means.join(counts).join(descriptive).reset_index()
    duration_columns = ["runtime_seconds", "training_seconds", "search_seconds"]
    duration = runtimes.groupby(["source_run"] + TASK_KEYS, dropna=False)[duration_columns].agg(["mean", "sum"])
    duration.columns = [f"{metric}_{aggregate}" for metric, aggregate in duration.columns]
    result = result.merge(duration.reset_index(), on=["source_run"] + TASK_KEYS, validate="many_to_one")
    result["metric_aggregation"] = "unweighted mean of five outer folds"
    result["comparison_scope"] = "development; extension comparison; reference selection unchanged"
    return result.sort_values(["threshold_name", "f2_positive", "source_run", "model", "feature_set"],
                              ascending=[True, False, True, True, True], kind="stable").reset_index(drop=True)


def compare_completed_runs(data, repo_root, extension_dir, reference_dir=None):
    """Validate both full runs before creating comparison files in extension only."""
    root, extension = Path(repo_root).resolve(), Path(extension_dir).resolve()
    reference = root / "results/phase3/full/phase3_v1" if reference_dir is None else Path(reference_dir).resolve()
    _require(extension != reference and not reference.is_relative_to(extension) and not extension.is_relative_to(reference),
             "Extension output must be separate from the reference")
    old, old_metrics, old_runtime = _verify_completed_run(data, root, reference, reference=True)
    new, new_metrics, new_runtime = _verify_completed_run(data, root, extension, reference=False)
    for key in ["procedure_role_identity_sha256", "inner_fold_identity_sha256", "membership_identity_sha256", "source_protocol"]:
        _require(old[key] == new[key], f"Reference/extension incompatibility: {key}")
    for package in ["scikit-learn", "numpy", "scipy"]:
        _require(old["runtime_packages"][package] == new["runtime_packages"][package], f"Metric/runtime dependency differs: {package}")
    metrics = pd.concat([old_metrics, new_metrics], ignore_index=True)
    _require(not metrics.duplicated(FOLD_KEYS).any(), "Duplicate model/set/procedure/fold/threshold configurations across runs")
    runtime = pd.concat([old_runtime, new_runtime], ignore_index=True)
    _require(not runtime.duplicated(TASK_KEYS + ["outer_fold"]).any(), "Duplicate per-fold runtime configurations across runs")
    summary = _summarize(metrics, runtime)
    joined = metrics.merge(runtime, on=["source_run"] + TASK_KEYS + ["outer_fold"], validate="many_to_one")
    evidence = {"reference": old, "extension": new, "compatible": True,
                "positive_class": 1, "score_direction": "larger score supports positive reported damage",
                "undefined_metric_policy": "precision/recall/F-scores zero; undefined rank metrics NaN; probabilities required for Brier/log loss",
                "metric_definitions": "exact same retained phase3_procedure.py; F2 positive-class beta=2; AP is Average Precision",
                "aggregation": "unweighted five-fold means; confusion counts summed explicitly; runtime per distinct outer fit",
                "selection_limit": "Comparison does not change the old selection/final procedure. A winner chosen from these development scores requires independent Phase-4 assessment.",
                "holdout_scores": 0, "application_predictions": 0}
    paths = {"fold_metrics": extension / "combined_outer_fold_metrics.csv.gz",
             "comparison": extension / "combined_comparison.csv.gz",
             "runtimes": extension / "combined_runtimes.csv.gz",
             "evidence": extension / "comparison_compatibility.json"}
    write_csv_gz(joined, paths["fold_metrics"])
    write_csv_gz(summary, paths["comparison"])
    write_csv_gz(runtime, paths["runtimes"])
    paths["evidence"].write_text(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return {"directory": extension, "fold_metrics": joined, "comparison": summary,
            "runtimes": runtime, "evidence": evidence, "paths": paths}
