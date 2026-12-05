"""Strict, read-only reuse of fold-local Phase-3-v1 RF+C/XGBoost+C choices.

No estimator is fitted and no search is executed here. Candidate enumeration is
replayed without fitting solely to authenticate the archived search records.
Failure is explicit: there is no retuning, final-parameter substitution or other
fallback. New calibration runners receive ID-keyed historical role assignments.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import ParameterSampler

from phase2_features import feature_columns
from phase2_io import file_sha256
from phase3_comparison import verify_reference_run
from phase3_models import XGBOOST_SPARSE_POLICY, search_space
from phase3_training import _assignments


TARGET_MODELS = ("xgboost", "random_forest")
PACKAGES = ("scikit-learn", "numpy", "scipy", "pandas", "xgboost")
REFERENCE_RELATIVE = Path("results/phase3/full/phase3_v1")
SNAPSHOT_RELATIVE = Path("results/phase3/source_snapshots/phase3_v1")


def _require(condition, message):
    if not condition:
        raise ValueError(f"Isotonic reference reuse rejected: {message}")


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Isotonic reference reuse rejected: cannot read JSON {path}: {error}") from error


def _nodes(path):
    return {node.name: node for node in ast.parse(Path(path).read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def _dump(node):
    return ast.dump(node, include_attributes=False)


def _digest(node):
    return hashlib.sha256(_dump(node).encode()).hexdigest()


def _expression(source):
    return ast.parse(source, mode="eval").body


def _statement(source):
    return ast.parse(source).body[0]


class _CompatibleLegacySyntax(ast.NodeTransformer):
    """Allow only inspected extension dispatch, resources, logs and audit fields."""

    def __init__(self, function):
        self.function = function

    def visit_FunctionDef(self, node):
        if node.name in {"make_pipeline", "search_space"}:
            expected = {
                "make_pipeline": "if model_name in EXTENSION_MODEL_NAMES:\n from phase3_extensions import make_extension_pipeline\n return make_extension_pipeline(model_name, set_name, variant, seed, training_context, estimator_jobs)",
                "search_space": "if model_name in EXTENSION_MODEL_NAMES:\n from phase3_extensions import extension_search_space\n return extension_search_space(model_name, smoke=smoke)",
            }
            node.body = [item for item in node.body if _dump(item) != _dump(_statement(expected[node.name]))]
        return self.generic_visit(node)

    def visit_Compare(self, node):
        if self.function == "balanced_candidates" and _dump(node) == _dump(_expression("model in ('xgboost', *EXTENSION_MODEL_NAMES)")):
            return _expression("model == 'xgboost'")
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if (self.function == "_fit_training_only" and
                _dump(node) == _dump(_statement("fitted_preprocess = procedure.base_estimator_.named_steps.get('preprocess')"))):
            return None
        return self.generic_visit(node)

    def visit_With(self, node):
        log = _statement("with (directory / 'inner_search.log').open('w') as log:\n with redirect_stdout(_ProgressTee(sys.stdout, log)):\n  search.fit(X.loc[base], y.loc[base].astype('int8'))")
        if self.function == "_fit_training_only" and _dump(node) == _dump(log):
            return copy.deepcopy(log.body[0].body[0])
        return self.generic_visit(node)

    def visit_Call(self, node):
        node = self.generic_visit(node)
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if self.function == "_fit_training_only" and name == "make_pipeline":
            for keyword in node.keywords:
                if keyword.arg == "estimator_jobs" and _dump(keyword.value) == _dump(_expression("config.estimator_jobs")):
                    keyword.value = ast.Constant(1)
        if self.function == "_fit_training_only" and name == "RandomizedSearchCV":
            node.keywords = [k for k in node.keywords if not (
                k.arg == "verbose" and _dump(k.value) == _dump(_expression("config.search_verbose")))]
        if self.function == "_outer_chunk" and name == "threadpool_limits":
            for keyword in node.keywords:
                if keyword.arg == "limits" and _dump(keyword.value) == _dump(_expression("config.estimator_jobs")):
                    keyword.value = ast.Constant(1)
        if self.function == "_fit_training_only" and name == "write_json" and len(node.args) == 2:
            if _dump(node.args[0]) == _dump(_expression("directory / 'fit.json'")) and isinstance(node.args[1], ast.Dict):
                values = {
                    "effective_model_class_weights": "getattr(fitted_model, 'effective_class_weights_', None)",
                    "model_thread_limit": "config.estimator_jobs",
                    "representation_audit": "getattr(fitted_preprocess.named_steps['columns'], 'audit_', None) if fitted_preprocess is not None else None",
                }
                kept = [(key, value) for key, value in zip(node.args[1].keys, node.args[1].values)
                        if not (isinstance(key, ast.Constant) and key.value in values and
                                _dump(value) == _dump(_expression(values[key.value])))]
                node.args[1].keys = [key for key, _ in kept]
                node.args[1].values = [value for _, value in kept]
        return node


def _source_compatibility(root, identity):
    root = Path(root)
    snapshot = root / SNAPSHOT_RELATIVE
    current = root / "notebooks/work"
    manifest = _json(snapshot / "manifest.json")
    for name in ("phase3_models.py", "phase3_training.py", "phase3_data.py", "phase3_procedure.py"):
        digest = file_sha256(snapshot / name)
        row = manifest[name]
        _require(digest == row["sha256"] == row["phase3_v1_recorded_sha256"] == identity["implementation_sha256"][name]
                 and row["matches_recorded_run"] is True, f"source snapshot identity mismatch: {name}")
    _require(file_sha256(current / "phase3_procedure.py") == identity["implementation_sha256"]["phase3_procedure.py"],
             "metric/score/calibration/threshold source changed")
    checks = {
        "phase3_models.py": ["FeatureAllowlist", "FitLocalXGBClassifier", "make_variant_preprocessor",
                              "model_feature_columns", "check_xgboost", "make_pipeline", "search_space"],
        "phase3_training.py": ["balanced_candidates", "_assignments", "search_metric", "_fit_training_only", "_outer_chunk"],
        "phase3_data.py": ["grouped_folds", "validate_local_folds"],
    }
    evidence = {}
    for filename, names in checks.items():
        archived, live = _nodes(snapshot / filename), _nodes(current / filename)
        for name in names:
            _require(name in archived and name in live, f"missing critical source definition: {filename}/{name}")
            normalized = _CompatibleLegacySyntax(name).visit(copy.deepcopy(live[name]))
            _require(_dump(normalized) == _dump(archived[name]), f"critical learning source changed: {filename}/{name}")
            evidence[f"{filename}:{name}"] = {"archived_ast_sha256": _digest(archived[name]),
                                               "current_normalized_ast_sha256": _digest(normalized)}
    # A new dispatch must remain unreachable for either reused core model.
    tree = ast.parse((current / "phase3_models.py").read_text())
    extension_names = next((ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "EXTENSION_MODEL_NAMES" for t in node.targets)), ())
    _require(not set(TARGET_MODELS) & set(extension_names), "core models were redirected to extension factories")
    archived_tree = ast.parse((snapshot / "phase3_models.py").read_text())
    sparse_policy = next(ast.literal_eval(node.value) for node in archived_tree.body if isinstance(node, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "XGBOOST_SPARSE_POLICY" for t in node.targets))
    _require(XGBOOST_SPARSE_POLICY == sparse_policy, "XGBoost sparse/null semantics changed")
    return {"critical_ast": evidence,
            "allowed_nonlearning_source_changes": ["unrelated extension dispatch", "estimator thread limit",
                                                   "search progress/logging", "additional audit export fields"],
            "historical_estimator_jobs": 1, "allowed_new_estimator_jobs": [1, 2],
            "hyperparameter_selection_scope": "inner three grouped folds on base role only",
            "outer_validation_labels_enter_selection": False,
            "XGBoost_sparse_policy": sparse_policy}


def _package_compatibility(identity):
    recorded = identity["runtime"]["packages"]
    versions = {}
    for name in PACKAGES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError(f"Isotonic reference reuse rejected: required package unavailable: {name}") from error
        _require(recorded.get(name) == version, f"package version mismatch: {name}, historical={recorded.get(name)!r}, current={version!r}")
        versions[name] = version
    return versions


def _archived_spaces(snapshot):
    function = _nodes(Path(snapshot) / "phase3_models.py")["search_space"]
    smoke_if = next(node for node in function.body if isinstance(node, ast.If) and _dump(node.test) == _dump(ast.Name(id="smoke", ctx=ast.Load())))
    assignment = next(node for node in smoke_if.orelse if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "spaces" for t in node.targets))
    all_spaces = ast.literal_eval(assignment.value)
    return {model: {"model__" + key: value for key, value in all_spaces[model].items()} for model in TARGET_MODELS}


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _candidate_replay(model, space):
    _require(space == search_space(model, smoke=False), f"core model search space changed: {model}")
    weight_key = "model__weight_mode" if model == "xgboost" else "model__class_weight"
    candidates = []
    for arm, weight in enumerate([None, "balanced"]):
        samples = list(ParameterSampler({**space, weight_key: [weight]}, n_iter=6, random_state=42 + arm))
        _require(len(samples) == 6, "archived weighting arm cannot replay six candidates")
        candidates.extend({key: [_plain(value)] for key, value in sample.items()} for sample in samples)
    # This is enumeration, not RandomizedSearchCV or an estimator fit.
    actual_order = list(ParameterSampler(candidates, n_iter=12, random_state=42))
    return candidates, _plain(actual_order)


def _parse_params(value):
    def unique(pairs):
        result = {}
        for key, item in pairs:
            _require(key not in result, f"duplicate parameter key: {key}")
            result[key] = item
        return result
    try:
        result = json.loads(value, object_pairs_hook=unique,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"nonfinite JSON {value}")))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Isotonic reference reuse rejected: invalid candidate params JSON: {error}") from error
    _require(isinstance(result, dict), "candidate params must be a JSON object")
    return result


def _verify_search_archive(directory, model, space, fit):
    directory = Path(directory)
    generated, order = _candidate_replay(model, space)
    _require(_json(directory / "candidate_configurations.json") == generated,
             f"candidate enumeration differs from archived spaces/seeds 42/43: {model}")
    results = pd.read_csv(directory / "search_results.csv.gz")
    splits = [f"split{i}_test_score" for i in range(3)]
    required = {"params", "rank_test_score", "mean_test_score", "std_test_score", *splits}
    _require(required.issubset(results) and len(results) == 12, "search results require exactly twelve candidates and three inner scores")
    params = [_parse_params(value) for value in results.params]
    _require(params == order, "actual CV candidate order differs from replayed RandomizedSearchCV enumeration")
    scores = results[splits].to_numpy(dtype=float)
    means = results.mean_test_score.to_numpy(dtype=float)
    stds = results.std_test_score.to_numpy(dtype=float)
    _require(np.isfinite(scores).all() and np.isfinite(means).all() and np.isfinite(stds).all(), "nonfinite inner F2 search score")
    _require(((scores >= 0) & (scores <= 1)).all(), "inner scores are outside positive-class F2 range")
    _require(np.allclose(means, scores.mean(axis=1), rtol=1e-12, atol=1e-12), "mean inner F2 does not equal unweighted three-fold mean")
    _require(np.allclose(stds, scores.std(axis=1), rtol=1e-12, atol=1e-12), "inner F2 standard deviation is inconsistent")
    ranks = rankdata(-means, method="min").astype(int)
    _require(np.array_equal(ranks, results.rank_test_score.to_numpy()), "search ranks disagree with inner F2")
    best = int(np.argmin(ranks))  # sklearn chooses the first rank-one candidate.
    _require(fit.get("best_params") == params[best], "fold best_params differ from first maximum-inner-F2 candidate")
    return {"candidate_count": 12, "weighting_arm_candidates": {"unweighted": 6, "balanced": 6},
            "candidate_seeds": [42, 43], "search_enumeration_seed": 42,
            "best_row_zero_based": best, "best_inner_mean_F2": float(means[best]),
            "best_inner_split_F2": scores[best].tolist(), "best_params": params[best],
            "best_tie_rule": "first rank-one candidate in actual CV candidate order",
            "scoring": "positive-class F2 at standard probability cutoff 0.5; larger is better",
            "verification_limit": "Archived split scores/ranks are authenticated and checked; per-candidate predictions were not retained and are not recomputed."}


def _read_assignments(path, columns):
    result = pd.read_csv(path)
    _require(result.columns.tolist() == ["EVENT_ID", *columns], f"assignment columns differ: {path}")
    _require(result.EVENT_ID.notna().all() and result.EVENT_ID.is_unique, f"assignment EVENT_IDs must be complete/unique: {path}")
    _require(not result.isna().any().any(), f"assignment values must be complete: {path}")
    return result.set_index("EVENT_ID")


def _recompute_assignments(data, membership, fold):
    train = membership.index[membership.cv_fold.ne(fold)]
    _, _, expected_roles, expected_inner, role_seed, inner_seed = _assignments(
        data.features.loc[train], data.labels.loc[train], data.metadata.loc[train, "EPISODE_ID"],
        {"calibration": "none", "tune_threshold": True}, fold)
    _require(role_seed == 4200 + fold and inner_seed == 42000 + fold, "deterministic role/inner seed derivation changed")
    return expected_roles, expected_inner


def _verify_assignments(directory, data, membership, fold, fit, expected):
    roles = _read_assignments(Path(directory) / "procedure_roles.csv", ["EPISODE_ID", "procedure_role"])
    inner = _read_assignments(Path(directory) / "inner_folds.csv", ["EPISODE_ID", "inner_fold"])
    for name, actual, recomputed in [("procedure roles", roles, expected[0]), ("inner folds", inner, expected[1])]:
        _require(set(actual.index) == set(recomputed.index), f"{name} contain missing/reserved/outer-validation events")
        try:
            pd.testing.assert_frame_equal(actual.sort_index(), recomputed.sort_index(), check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError(f"Isotonic reference reuse rejected: {name} do not match deterministic training-only recomputation") from error
    _require(set(roles.procedure_role) == {"base", "threshold"}, "unexpected historical procedure roles")
    _require(roles.groupby("EPISODE_ID").procedure_role.nunique().eq(1).all(), "episodes cross base/threshold roles")
    base = roles.index[roles.procedure_role.eq("base")]
    reserved = roles.index[roles.procedure_role.eq("threshold")]
    _require(set(inner.index) == set(base) and not set(inner.index) & set(reserved), "inner tuning includes reserved events")
    _require(set(inner.inner_fold) == {0, 1, 2} and inner.groupby("EPISODE_ID").inner_fold.nunique().eq(1).all(), "inner folds are not episode-disjoint")
    for number in range(3):
        for mask in [inner.inner_fold.eq(number), inner.inner_fold.ne(number)]:
            _require(set(data.labels.loc[inner.index[mask]].unique()) == {0, 1}, "both classes required in each actual inner role")
    classes = {str(int(k)): int(v) for k, v in data.labels.loc[base].value_counts().sort_index().items()}
    _require(fit.get("actual_base_class_counts") == classes, "recorded base training classes disagree with reused IDs")
    _require(fit["procedure"]["role_events"] == {str(k): int(v) for k, v in roles.procedure_role.value_counts().items()}, "recorded role event counts disagree")
    train = membership.index[membership.cv_fold.ne(fold)]
    return roles.reindex(train), inner.reindex(train[train.isin(base)]), {
        "base_events": len(base), "reserved_threshold_events": len(reserved), "base_class_counts": classes,
        "role_seed": 4200 + fold, "inner_seed": 42000 + fold,
        "recomputed_from_historical_source_order": True, "reserved_or_outer_events_used_for_tuning": False}


def verify_isotonic_reference(data, repo_root):
    """Authenticate RF+C/XGBoost+C fold choices/roles for later calibration fits.

    This returns only original outer-fold best parameters. The final-development
    winner's parameters are never consulted. All reference files remain read-only.
    """
    root = Path(repo_root).resolve()
    reference, snapshot = root / REFERENCE_RELATIVE, root / SNAPSHOT_RELATIVE
    try:
        completed = verify_reference_run(data, root)
        identity = _json(reference / "identity.json")
        _require(identity["configuration"].get("estimator_jobs") == 1, "unexpected historical estimator resource configuration")
        sources = _source_compatibility(root, identity)
        packages = _package_compatibility(identity)
        for name, expected in identity["phase2_identity"]["phase2_implementation_sha256"].items():
            _require(file_sha256(root / "notebooks/work" / name) == expected, f"Phase-2 preprocessing implementation changed: {name}")
        for name, expected in identity["phase2_identity"]["input_sha256"].items():
            _require(file_sha256(root / "results/phase2" / name) == expected, f"Phase-2 input/feature-policy bytes changed: {name}")
        _require(data.features.columns.tolist() == feature_columns("C"), "C feature allowlist differs from Phase 2")
        membership = pd.read_csv(reference / "development_membership.csv").set_index("EVENT_ID")
        development = data.manifest.index[data.manifest.part.eq("dev")]
        _require(membership.index.equals(development), "historical development source order differs from current deterministic records")
        _require(data.features.index.equals(data.manifest.index) and data.features.index.equals(data.metadata.index)
                 and data.features.index.equals(data.labels.index), "current data tables are not ID-aligned")
        spaces = _archived_spaces(snapshot)
        expected_assignments = {fold: _recompute_assignments(data, membership, fold) for fold in range(5)}
        folds = {model: {} for model in TARGET_MODELS}
        file_hashes = {}
        for model in TARGET_MODELS:
            parents = list((reference / "outer").glob(f"*_{model}_C_base_none"))
            _require(len(parents) == 1, f"expected one original {model}+C outer procedure directory")
            for fold in range(5):
                directory = parents[0] / f"fold_{fold}"
                fit = _json(directory / "fit.json")
                _require(fit.get("role_seed") == 4200 + fold and fit.get("inner_seed") == 42000 + fold, "recorded fold seeds differ")
                _require(fit.get("hyperparameter_selection_scope") == "base role only; inner three episode-disjoint folds", "archived selection scope is not base-only inner CV")
                _require(fit.get("raw_model_features") == feature_columns("C"), "archived fitted C features differ")
                _require(fit["procedure"].get("context") == f"{model}/C/base/{fold}", "fit context is not the requested original outer fold")
                search = _verify_search_archive(directory, model, spaces[model], fit)
                roles, inner, assignment = _verify_assignments(directory, data, membership, fold, fit, expected_assignments[fold])
                hashes = {name: file_sha256(directory / name) for name in
                          ["fit.json", "search_results.csv.gz", "candidate_configurations.json", "procedure_roles.csv", "inner_folds.csv", "complete.json"]}
                relative = str(directory.relative_to(root))
                file_hashes[relative] = hashes
                provenance = {"source_run": "phase3_v1", "source_directory": relative, "model": model,
                              "feature_set": "C", "outer_fold": fold, "file_sha256": hashes,
                              "search": search, "assignments": assignment,
                              "hyperparameters_reused_without_search": True, "final_development_parameters_used": False}
                folds[model][fold] = {"best_params": dict(fit["best_params"]), "roles": roles,
                                      "inner_folds": inner, "provenance": provenance}
        reuse_identity = {"reference_identity_sha256": file_sha256(reference / "identity.json"),
                          "reference_run": "phase3_v1", "models": list(TARGET_MODELS), "feature_set": "C",
                          "phase2_identity": data.identity, "reference_file_sha256": file_hashes,
                          "source_compatibility": sources, "packages": packages}
        evidence = {"completed_reference": completed, "source_compatibility": sources,
                    "package_compatibility": packages, "interpreter": sys.executable,
                    "reference_identity": identity, "no_fits_or_hyperparameter_search_executed": True,
                    "candidate_enumeration_only": True, "model_fold_choices_verified": 10,
                    "outer_validation_labels_used_for_reuse_selection": False,
                    "final_development_parameters_used": False, "holdout_scores": 0, "application_predictions": 0}
        return {"identity": reuse_identity, "evidence": evidence, "folds": folds}
    except ValueError:
        raise
    except (KeyError, OSError, TypeError, StopIteration, SyntaxError) as error:
        raise ValueError(f"Isotonic reference reuse rejected: incomplete or incompatible reference: {error}") from error
