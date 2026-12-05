"""Read-only Phase-2 handover and local, episode-disjoint Phase-3 subdivisions.

No raw feature engineering or statistically fitted preprocessing is duplicated.
Every external table is joined/reindexed by EVENT_ID, never by row position.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from phase2_features import FEATURE_SETS, WIND_METADATA_COLUMNS, feature_columns, validate_policy_features
from phase2_io import REFERENCE_COUNTS, file_sha256
from phase2_splits import validate_split


TARGET = "PROPERTY_DAMAGE_BINARY"
PARTITION_REFERENCE = {"dev": 210620, "holdout": 52656, "unlabeled": 74675}


@dataclass
class Phase3Data:
    features: pd.DataFrame
    wind: pd.DataFrame
    labels: pd.Series
    metadata: pd.DataFrame
    manifest: pd.DataFrame
    identity: dict
    integrity: dict[str, pd.DataFrame]


def _read_contract_table(directory, schema, name):
    """Read exactly the documented columns/dtypes and standard pandas NA rules."""
    spec = schema.loc[schema.artifact.eq(name)].sort_values("position")
    if spec.empty or spec.column.duplicated().any():
        raise ValueError(f"Missing or ambiguous export schema: {name}")
    # The policy is descriptive metadata: its exported schema declares literal
    # empty strings in C_block/supplies_model_features, rather than missingness.
    # Model inputs, labels, wind helpers and record tables keep standard NA rules.
    keep_default_na = name != "feature_policy.csv.gz"
    frame = pd.read_csv(directory / name, dtype=dict(zip(spec.column, spec.dtype)),
                        keep_default_na=keep_default_na, low_memory=False)
    if frame.columns.tolist() != spec.column.tolist():
        raise ValueError(f"Export column/order mismatch: {name}")
    if frame.isna().sum().tolist() != spec.missing.astype(int).tolist():
        raise ValueError(f"Export NA counts disagree with contract: {name}")
    for column, expected in zip(spec.column, spec.dtype):
        if str(frame[column].dtype) != expected:
            raise ValueError(f"Export dtype mismatch: {name}/{column}: {frame[column].dtype} != {expected}")
    return frame


def _keyed(frame, name):
    if "EVENT_ID" not in frame or frame.EVENT_ID.isna().any() or not frame.EVENT_ID.is_unique:
        raise ValueError(f"{name}: EVENT_ID must be complete and unique")
    return frame.set_index("EVENT_ID")


def align_event_tables(features, **tables):
    """Validate exact ID populations, then align independent tables to features."""
    if features.index.name != "EVENT_ID" or features.index.hasnans or not features.index.is_unique:
        raise ValueError("features: complete unique EVENT_ID index required")
    aligned = {}
    for name, frame in tables.items():
        if frame.index.name != "EVENT_ID" or frame.index.hasnans or not frame.index.is_unique:
            raise ValueError(f"{name}: complete unique EVENT_ID index required")
        if len(frame) != len(features) or not frame.index.difference(features.index).empty:
            raise ValueError(f"{name}: missing/extra EVENT_ID population")
        aligned[name] = frame.reindex(features.index)
    return aligned


def _reference_table(computed, expected):
    result = pd.DataFrame({"computed": computed, "reference": expected})
    result["difference"] = result.computed - result.reference
    result["agrees"] = result.difference.eq(0)
    if not result.agrees.all():
        warnings.warn("Phase-2 reference-count deviation requires investigation; no data adjusted:\n" +
                      result.to_string(), RuntimeWarning)
    return result


def load_phase2(repo_root):
    """Load validated exported deterministic records, preserving unknown labels.

    The compressed contract artifacts are authoritative. Uncompressed copies and
    globally transformed matrices are never read. All files remain read-only.
    """
    root = Path(repo_root).resolve()
    directory = root / "results" / "phase2"
    filenames = ["deterministic_features.csv.gz", "wind_processing_metadata.csv.gz",
                 "labels.csv.gz", "record_metadata.csv.gz", "split_manifest.csv",
                 "feature_preprocessing_parameters.json", "export_schema.csv.gz",
                 "ordered_feature_types.csv.gz", "feature_policy.csv.gz",
                 "source_inventory.csv.gz", "source_schema.csv.gz", "run_metadata.json",
                 "split_identity.json"]
    input_hashes = {name: file_sha256(directory / name) for name in filenames}
    inventory = pd.read_csv(directory / "artifact_inventory.csv.gz")
    if inventory.artifact.duplicated().any():
        raise ValueError("Ambiguous Phase-2 artifact inventory")
    inventory = inventory.set_index("artifact")
    for name, digest in input_hashes.items():
        if name not in inventory.index or inventory.loc[name, "sha256"] != digest:
            raise ValueError(f"Phase-2 artifact inventory hash mismatch: {name}")
    input_hashes["artifact_inventory.csv.gz"] = file_sha256(directory / "artifact_inventory.csv.gz")
    parameters = json.loads((directory / "feature_preprocessing_parameters.json").read_text())
    run_metadata = json.loads((directory / "run_metadata.json").read_text())
    split_identity = json.loads((directory / "split_identity.json").read_text())
    if parameters["feature_sets"] != FEATURE_SETS:
        raise ValueError("Phase-2 FEATURE_SETS differ from exported contract")
    if parameters["model_column_counts"] != {s: len(feature_columns(s)) for s in FEATURE_SETS}:
        raise ValueError("Phase-2 feature counts disagree")
    if parameters["wind_processing_columns"] != WIND_METADATA_COLUMNS:
        raise ValueError("Phase-2 wind helper contract differs")
    sets = {s: set(feature_columns(s)) for s in FEATURE_SETS}
    if not sets["A"] < sets["B"] < sets["C"]:
        raise ValueError("Feature sets must satisfy A < B < C")
    for filename, expected in run_metadata["implementation_sha256"].items():
        if file_sha256(root / "notebooks" / "work" / filename) != expected:
            raise ValueError(f"Phase-2 implementation differs from export: {filename}; regenerate/inspect explicitly")
    if input_hashes["split_manifest.csv"] != split_identity["manifest_sha256"]:
        raise ValueError("Immutable split-manifest SHA256 mismatch")
    schema = pd.read_csv(directory / "export_schema.csv.gz")
    loaded = {name: _read_contract_table(directory, schema, name) for name in [
        "deterministic_features.csv.gz", "wind_processing_metadata.csv.gz", "labels.csv.gz",
        "record_metadata.csv.gz", "split_manifest.csv", "ordered_feature_types.csv.gz",
        "feature_policy.csv.gz", "source_inventory.csv.gz", "source_schema.csv.gz"]}
    features = _keyed(loaded["deterministic_features.csv.gz"], "features")
    aligned = align_event_tables(features, **{
        "wind": _keyed(loaded["wind_processing_metadata.csv.gz"], "wind"),
        "labels": _keyed(loaded["labels.csv.gz"], "labels"),
        "metadata": _keyed(loaded["record_metadata.csv.gz"], "metadata"),
        "manifest": _keyed(loaded["split_manifest.csv"], "manifest")})
    wind, labels, metadata, manifest = (aligned[k] for k in ["wind", "labels", "metadata", "manifest"])
    if labels.columns.tolist() != [TARGET]:
        raise ValueError("Labels export must contain only the nullable binary target")
    labels = labels[TARGET]
    if not labels.dropna().isin([0, 1]).all():
        raise ValueError("Invalid known binary labels")
    validate_policy_features(features, loaded["feature_policy.csv.gz"])
    if features.dtypes.astype(str).to_dict() != parameters["feature_dtypes"]:
        raise ValueError("Feature dtype map disagrees with parameter contract")
    if wind.dtypes.astype(str).to_dict() != parameters["wind_metadata_dtypes"]:
        raise ValueError("Wind dtype map disagrees with parameter contract")
    ordered = loaded["ordered_feature_types.csv.gz"]
    for set_name, spec in FEATURE_SETS.items():
        local = ordered.loc[ordered["set"].eq(set_name)].sort_values("position")
        if local.column.tolist() != feature_columns(set_name):
            raise ValueError(f"Ordered feature contract differs for {set_name}")
        expected_types = ["categorical"] * len(spec["categorical"]) + ["numeric"] * len(spec["numeric"])
        if local.type.tolist() != expected_types:
            raise ValueError(f"Feature type contract differs for {set_name}")
    for column in ["EVENT_TYPE", "WFO", "YEAR"]:
        if not features[column].eq(metadata[column]).all():
            raise ValueError(f"Metadata/model EVENT_ID alignment disagrees: {column}")
    if not metadata[["part", "cv_fold"]].equals(manifest[["part", "cv_fold"]]):
        raise ValueError("Record partition metadata differs from immutable manifest")
    if not features.WIND_KT.isna().equals(wind.__WIND_ESTIMATE_MASKED | wind.__WIND_ORIGINAL_MISSING):
        raise ValueError("WIND_KT masks disagree with separate helper metadata")
    if not features.MAGNITUDE_TYPE.eq(wind.__WIND_MAGNITUDE_TYPE).all():
        raise ValueError("Wind helper and model MAGNITUDE_TYPE disagree")
    split_checks = validate_split(metadata, labels, manifest)
    # Match the persisted identity digests; source record order is irrelevant.
    from phase2_splits import _frame_digest
    if _frame_digest(labels.sort_index().astype("Int8").to_frame("y")) != split_identity["label_digest"]:
        raise ValueError("Nullable target identity digest differs from persisted split")
    if _frame_digest(metadata[["EPISODE_ID"]].sort_index()) != split_identity["episode_assignment_digest"]:
        raise ValueError("Episode identity digest differs from persisted split")
    source_inventory = loaded["source_inventory.csv.gz"]
    source_columns = ["SOURCE_YEAR", "SOURCE_FILENAME", "SOURCE_SHA256", "rows", "columns"]
    sources = source_inventory[source_columns].sort_values("SOURCE_YEAR").to_dict("records")
    if sources != split_identity["source_identity"]:
        raise ValueError("Source inventory differs from split identity")
    raw_hashes = {}
    for row in source_inventory.itertuples():
        digest = file_sha256(root / row.SOURCE_FILENAME)
        if digest != row.SOURCE_SHA256 or digest != run_metadata["source_sha256"][row.SOURCE_FILENAME]:
            raise ValueError(f"Raw NOAA source identity mismatch: {row.SOURCE_FILENAME}")
        raw_hashes[row.SOURCE_FILENAME] = digest
    if int(source_inventory.rows.sum()) != len(features):
        raise ValueError("Source row inventory differs from exported event count")
    computed = {"all_events": len(labels), "known_labels": int(labels.notna().sum()),
                "unknown_labels": int(labels.isna().sum()), "reported_zero": int(labels.eq(0).sum()),
                "reported_positive": int(labels.eq(1).sum())}
    references = _reference_table(computed, REFERENCE_COUNTS)
    partitions = _reference_table(manifest.part.value_counts().to_dict(), PARTITION_REFERENCE)
    identity = {"input_sha256": input_hashes, "raw_source_sha256": raw_hashes,
                "phase2_implementation_sha256": run_metadata["implementation_sha256"],
                "split_identity": split_identity, "phase2_run_metadata": run_metadata,
                "na_policy": "pandas standard NA recognition; exact exported per-column missing counts",
                "descriptive_metadata_na_policy": "feature_policy literal empty strings preserved, as declared by its zero-missing schema",
                "join_key": "EVENT_ID"}
    integrity = {"reference_counts": references, "partition_counts": partitions,
                 "split_checks": split_checks, "alignment_checks": pd.DataFrame([
                     {"table": name, "events": len(frame), "unique_complete_EVENT_ID": True,
                      "one_to_one_ID_alignment": frame.index.equals(features.index)}
                     for name, frame in {"features": features, **aligned}.items()])}
    return Phase3Data(features, wind, labels, metadata, manifest, identity, integrity)


def validate_local_folds(y, groups, folds):
    """Reject parent-dataset indices, overlap, single classes, or incomplete OOF."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    if y.ndim != 1 or groups.ndim != 1 or len(y) != len(groups):
        raise ValueError("Aligned one-dimensional y/groups required")
    if pd.isna(groups).any() or pd.isna(y).any() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Complete groups and both known binary classes required")
    seen = np.zeros(len(y), dtype=np.int8)
    for train, validation in folds:
        train, validation = np.asarray(train), np.asarray(validation)
        for indices in [train, validation]:
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("Local fold indices must be one-dimensional integers")
            if len(indices) != len(np.unique(indices)) or not len(indices):
                raise ValueError("Fold roles must be nonempty without duplicate indices")
            if indices.min() < 0 or indices.max() >= len(y):
                raise ValueError("Fold indices are not local to this actual subset")
        if np.intersect1d(train, validation).size or len(train) + len(validation) != len(y):
            raise ValueError("Each fold must be a disjoint complete local partition")
        if np.intersect1d(groups[train], groups[validation]).size:
            raise ValueError("EPISODE_ID crosses training/validation")
        if set(np.unique(y[train])) != {0, 1} or set(np.unique(y[validation])) != {0, 1}:
            raise ValueError("Each training/validation role requires both classes")
        seen[validation] += 1
    if not np.all(seen == 1):
        raise ValueError("Local validation folds must cover every record exactly once")
    return True


def grouped_folds(y, groups, n_splits=3, seed=42):
    """Create deterministic local SGKF indices and verify all actual roles."""
    if hasattr(y, "index") and hasattr(groups, "index") and not y.index.equals(groups.index):
        raise ValueError("y and EPISODE_ID Series must be aligned by EVENT_ID")
    y_array, group_array = np.asarray(y), np.asarray(groups)
    if (y_array.ndim != 1 or group_array.ndim != 1 or len(y_array) != len(group_array)
            or pd.isna(y_array).any() or pd.isna(group_array).any()):
        raise ValueError("Complete aligned one-dimensional labels and episodes required")
    if set(np.unique(y_array)) != {0, 1}:
        raise ValueError("Both known binary classes are required")
    if not isinstance(n_splits, int) or n_splits < 2 or len(np.unique(group_array)) < n_splits:
        raise ValueError("n_splits must be at least two and no greater than distinct episodes")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(y_array)), y_array.astype("int8"), group_array))
    validate_local_folds(y_array, group_array, folds)
    return folds


def smoke_development_ids(data, max_events=1500, seed=42):
    """Select whole development episodes with deliberately protected wind donors.

    Each stored fold contributes at least twelve distinct MG and twelve MS
    donor episodes, examples of EG/ES, and both target classes. Random episode
    filling is target-independent after these technical coverage constraints.
    A too-small budget raises instead of trimming episodes or training silently.
    """
    dev = data.manifest.part.eq("dev")
    meta = data.metadata.loc[dev, ["EPISODE_ID", "cv_fold"]].copy()
    meta["kind"] = data.wind.loc[dev, "__WIND_MAGNITUDE_TYPE"]
    meta["y"] = data.labels.loc[dev].astype("int8")
    sizes = meta.groupby("EPISODE_ID").size()
    rng = np.random.default_rng(seed)
    selected = set()
    for fold in range(5):
        local = meta.loc[meta.cv_fold.eq(fold)]
        for kind in ["MG", "MS", "EG", "ES"]:
            candidates = local.loc[local.kind.eq(kind), "EPISODE_ID"].unique()
            rng.shuffle(candidates)
            # Small episodes keep the smoke budget bounded. Tie breaking uses
            # the fixed RNG and only technical episode sizes, never scores.
            candidates = sorted(candidates, key=lambda episode: sizes[episode])
            required = 12 if kind in ["MG", "MS"] else 1
            if len(candidates) < required:
                raise ValueError(f"Smoke fold {fold}: fewer than {required} {kind} episodes")
            selected.update(candidates[:required])
        for label in [0, 1]:
            candidates = local.loc[local.y.eq(label), "EPISODE_ID"].unique()
            rng.shuffle(candidates)
            if not len(candidates):
                raise ValueError(f"Smoke fold {fold}: class {label} missing")
            selected.add(min(candidates, key=lambda episode: sizes[episode]))
    total = int(sizes.loc[list(selected)].sum())
    if total > max_events:
        raise ValueError(f"Smoke coverage constraints require {total} events; increase max_events={max_events}")
    candidates = sizes.index.to_numpy(copy=True)
    rng.shuffle(candidates)
    for episode in candidates:
        if episode not in selected and total + sizes[episode] <= max_events:
            selected.add(episode)
            total += int(sizes[episode])
        if total == max_events:
            break
    ids = meta.index[meta.EPISODE_ID.isin(selected)].sort_values()
    selected_meta = meta.loc[ids]
    for fold in range(5):
        train = selected_meta.cv_fold.ne(fold)
        validation = ~train
        if set(selected_meta.loc[validation, "y"].unique()) != {0, 1}:
            raise ValueError(f"Smoke outer fold {fold}: both classes required")
        if not {"MG", "MS"}.issubset(set(selected_meta.loc[train, "kind"])):
            raise ValueError(f"Smoke outer fold {fold}: MG/MS donors required")
    return ids
