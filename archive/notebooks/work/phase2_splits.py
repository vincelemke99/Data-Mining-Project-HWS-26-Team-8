"""Episode-disjoint damage partitions and training-local coverage audits.

This module never reads planning documents, rewrites the repository's split, or
uses the cleaned CSV as a feature/target input. The latter is read only when
auditing the provenance of an existing split. Unknown labels remain unknown.
"""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


SEED = 42
N_SPLITS = 5
TARGET_DEFINITION = "reported property USD: explicit zero=0, positive=1, missing=unknown"


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _frame_digest(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    ).hexdigest()


def _id_table(frame):
    if "EVENT_ID" in frame.columns:
        result = frame.copy()
    elif frame.index.name == "EVENT_ID":
        result = frame.reset_index()
    else:
        raise ValueError("An explicit EVENT_ID column or named EVENT_ID index is required.")
    if result.EVENT_ID.isna().any() or not result.EVENT_ID.is_unique:
        raise ValueError("EVENT_ID must be complete and unique.")
    return result


def _aligned(raw, y):
    records = _id_table(raw)
    if not y.index.is_unique or y.index.name != "EVENT_ID":
        raise ValueError("y must have a unique EVENT_ID index.")
    if set(records.EVENT_ID) != set(y.index):
        raise ValueError("Raw data and y do not cover exactly the same EVENT_IDs.")
    if not y.dropna().isin([0, 1]).all():
        raise ValueError("Only binary known labels and unknown labels are allowed.")
    if records.EPISODE_ID.isna().any():
        raise ValueError("Missing EPISODE_ID prevents a verified grouped split.")
    return records.set_index("EVENT_ID").sort_index(), y.sort_index()


def validate_split(raw, y, manifest):
    """Validate complete unique coverage, label pools, classes, and grouping."""
    records, labels = _aligned(raw, y)
    manifest = _id_table(manifest)
    if not {"part", "cv_fold"}.issubset(manifest):
        raise ValueError("Split manifest lacks part/cv_fold.")
    if set(manifest.EVENT_ID) != set(records.index):
        raise ValueError("Split manifest has missing or extra EVENT_IDs.")
    sp = manifest.set_index("EVENT_ID").reindex(records.index)
    if not sp.part.isin(["dev", "holdout", "unlabeled"]).all():
        raise ValueError("Unexpected or missing partition labels.")
    if not sp.part.eq("unlabeled").equals(labels.isna()):
        raise ValueError("Split labeled/application membership conflicts with validated y.")
    if not sp.loc[sp.part.eq("dev"), "cv_fold"].isin(range(N_SPLITS)).all():
        raise ValueError("Every development event needs one internal fold in 0..4.")
    if not sp.loc[sp.part.ne("dev"), "cv_fold"].eq(-1).all():
        raise ValueError("Holdout/application records must have cv_fold=-1.")
    rows = []
    dev = sp.part.eq("dev")
    hold = sp.part.eq("holdout")
    contexts = [("development_holdout", dev, hold)]
    for fold in range(N_SPLITS):
        validation = dev & sp.cv_fold.eq(fold)
        contexts.append((f"internal_fold_{fold}", dev & ~validation, validation))
    seen_validation = np.zeros(len(sp), dtype=np.int8)
    for context, train, evaluation in contexts:
        train_episodes = set(records.loc[train, "EPISODE_ID"])
        evaluation_episodes = set(records.loc[evaluation, "EPISODE_ID"])
        overlap = len(train_episodes & evaluation_episodes)
        if overlap:
            raise ValueError(f"{context}: {overlap} episodes cross train/evaluation.")
        if context.startswith("internal"):
            seen_validation += evaluation.to_numpy(dtype=np.int8)
            if not (train | evaluation).equals(dev):
                raise ValueError(f"{context}: incomplete development coverage.")
        elif not (train | evaluation).equals(labels.notna()):
            raise ValueError("Development/holdout do not exactly cover known labels.")
        for role, mask in [("train", train), ("evaluation", evaluation)]:
            local_y = labels.loc[mask]
            if set(local_y.unique()) != {0, 1}:
                raise ValueError(f"{context}/{role}: both known classes are required.")
            rows.append({
                "context": context, "role": role, "events": int(mask.sum()),
                "episodes": int(records.loc[mask, "EPISODE_ID"].nunique()),
                "class_0": int(local_y.eq(0).sum()), "class_1": int(local_y.eq(1).sum()),
                "positive_fraction": float(local_y.mean()), "episode_overlap": overlap,
                "unique_complete_coverage": True,
            })
    if not np.array_equal(seen_validation, dev.to_numpy(dtype=np.int8)):
        raise ValueError("Every development event must validate exactly once.")
    return pd.DataFrame(rows)


def _audit_existing_candidate(raw, y, repo_root):
    """Verify the legacy split against the *current* raw records and target.

    The original cleaned snapshot must contain the same 51 columns and records.
    Its documented whitespace cleanup is applied only to a comparison copy.
    Exact Decimal parsing independently confirms its numeric damage amounts.
    This proves compatibility of the current data artefacts; it does not invent
    an unavailable historical compressed-source hash manifest.
    """
    candidate = Path(repo_root) / "splits.csv"
    cleaned = Path(repo_root) / "StormEvents_2020_2024_cleaned.csv.gz"
    audit = {"candidate": "splits.csv", "exists": candidate.exists(), "accepted": False}
    if not candidate.exists():
        audit["reason"] = "No pre-existing damage split artifact."
        return None, audit
    audit["candidate_sha256"] = _file_sha256(candidate)
    try:
        if not cleaned.exists():
            raise ValueError("No associated data snapshot available to verify source/target identity.")
        records, labels = _aligned(raw, y)
        other = pd.read_csv(cleaned, compression="gzip", low_memory=False)
        audit["associated_data_sha256"] = _file_sha256(cleaned)
        other = _id_table(other).set_index("EVENT_ID").sort_index()
        if not other.index.equals(records.index):
            raise ValueError("Associated snapshot EVENT_ID population differs from current raw exports.")
        if not set(records.columns).issubset(other.columns):
            raise ValueError("Associated snapshot lacks original NOAA columns.")
        mismatch_columns = {}
        normalization_counts = {}
        for column in records.columns:
            expected = records[column]
            if pd.api.types.is_string_dtype(expected.dtype):
                normalized = expected.astype("string").str.strip()
                normalized = normalized.mask(normalized.eq(""), pd.NA)
                normalization_counts[column] = int(
                    (~(expected.eq(normalized) | (expected.isna() & normalized.isna())).fillna(False)).sum()
                )
                expected = normalized
            observed = other[column]
            equal = (expected.eq(observed) | (expected.isna() & observed.isna())).fillna(False)
            if not equal.all():
                mismatch_columns[column] = int((~equal).sum())
        if mismatch_columns:
            raise ValueError(f"Associated snapshot differs in original columns: {mismatch_columns}")
        # Same grammar/suffix semantics as the validated Phase-1 definition.
        pattern = re.compile(r"^(?P<amount>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<suffix>[A-Za-z]*)$")
        multipliers = {"": Decimal(1), "K": Decimal(1000),
                       "M": Decimal(1000000), "B": Decimal(1000000000)}
        if not records.DAMAGE_PROPERTY.dropna().map(lambda value: isinstance(value, str)).all():
            raise TypeError("Non-string observed property amounts cannot be silently coerced.")
        text = records.DAMAGE_PROPERTY.astype("string").str.strip()
        lookup = {}
        for value in text.dropna().unique():
            match = pattern.fullmatch(value)
            if match is None or match["suffix"] not in multipliers:
                raise ValueError(f"Unsupported current property amount: {value!r}")
            amount = Decimal(match["amount"]) * multipliers[match["suffix"]]
            if not amount.is_finite() or amount < 0:
                raise ValueError(f"Invalid property amount: {value!r}")
            lookup[value] = float(amount)
        expected_usd = text.map(lookup).astype("float64")
        observed_usd = other.DAMAGE_PROPERTY_USD.astype("float64")
        if not expected_usd.isna().equals(observed_usd.isna()):
            raise ValueError("Associated snapshot changes unknown damage amounts.")
        known = expected_usd.notna()
        expected_values = expected_usd.loc[known].to_numpy()
        observed_values = observed_usd.loc[known].to_numpy()
        # CSV float representations can differ at sub-cent machine precision;
        # use the same rtol/atol as Phase 1's independent numeric check.
        close = np.isclose(expected_values, observed_values, rtol=1e-12, atol=1e-6)
        if not close.all():
            raise ValueError("Associated snapshot USD amounts differ from validated Decimal parsing.")
        audit["usd_comparison_rtol"] = 1e-12
        audit["usd_comparison_atol"] = 1e-6
        audit["usd_float_unequal_records_within_tolerance"] = int((expected_values != observed_values).sum())
        audit["usd_max_absolute_float_difference"] = float(np.abs(expected_values - observed_values).max())
        observed_y = observed_usd.gt(0).astype("Int8").where(observed_usd.notna())
        if not observed_y.equals(labels.astype("Int8")):
            raise ValueError("Associated snapshot binary target differs from validated y.")
        manifest = pd.read_csv(candidate)
        validate_split(raw, y, manifest)
        audit.update({
            "accepted": True,
            "reason": "All current original NOAA values, EVENT_IDs, USD/target definitions, and episode-disjoint partitions verified.",
            "original_columns_verified": int(len(records.columns) + 1),
            "comparison_only_text_normalizations": sum(normalization_counts.values()),
            "historical_hash_manifest_available": False,
            "identity_evidence": "Current snapshot record/value equality to the five independently selected and hashed raw exports; no claim about unavailable historical byte hashes.",
        })
        return manifest[["EVENT_ID", "part", "cv_fold"]], audit
    except (ValueError, KeyError, AssertionError, AttributeError, TypeError) as exc:
        audit["reason"] = f"Candidate rejected after verification: {type(exc).__name__}: {exc}"
        return None, audit


def _reuse_provenance(metadata):
    """Describe persisted assignments separately from feature implementation.

    The repository generator is inspectable evidence of its algorithm, not a
    historical execution log. In particular, the unused ``new_split_rule`` in
    older Phase-2 identity files does not describe a reused root manifest.
    """
    result = dict(metadata)
    if metadata.get("origin") == "verified_existing_root_split":
        result["partition_provenance"] = {
            "assignment_source": "root splits.csv, copied after identity validation",
            "repository_generator": "notebooks/main.ipynb, split-generation cell",
            "generator_input_order": "labeled rows in the associated cleaned snapshot's original order; not EVENT_ID-sorted",
            "generator_method": "first StratifiedGroupKFold(5, shuffle=True, random_state=42) split for holdout; separate five development-only grouped/stratified folds",
            "historical_execution_log_available": False,
            "evidence_limit": "Stored assignments and validated source/target/episode identity are authoritative; generator code is not proof of a historical execution.",
            "legacy_new_split_rule_applied": False,
        }
    result["feature_implementation_affects_partition_identity"] = False
    return result


def get_or_create_split(raw, y, source_inventory, repo_root, output_dir):
    """Reuse verified assignments; optionally persist a validated root copy.

    Returns ``manifest, checks, candidate_audit, metadata``. The root split is
    read-only. No new partition is generated. Existing Phase-2 files are never
    replaced on mismatch; feature changes do not change partition identity.
    """
    records, labels = _aligned(raw, y)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.csv"
    metadata_path = output_dir / "split_identity.json"
    inventory = source_inventory.reset_index(drop=True).copy()
    identity_columns = [c for c in ["SOURCE_YEAR", "SOURCE_FILENAME", "SOURCE_SHA256", "rows", "columns"]
                        if c in inventory]
    if "SOURCE_SHA256" not in identity_columns:
        raise ValueError("Compressed source SHA-256 inventory is required.")
    source_identity = inventory[identity_columns].sort_values("SOURCE_YEAR").to_dict("records")
    identity = {
        "target_definition": TARGET_DEFINITION, "source_identity": source_identity,
        "label_digest": _frame_digest(labels.astype("Int8").to_frame("y")),
        "episode_assignment_digest": _frame_digest(records[["EPISODE_ID"]]),
    }
    if manifest_path.exists() != metadata_path.exists():
        raise ValueError("Incomplete Phase-2 split state: manifest/identity must both exist; inspect without overwriting.")
    if manifest_path.exists():
        metadata = json.loads(metadata_path.read_text())
        for key, expected in identity.items():
            if metadata.get(key) != expected:
                raise ValueError(f"Persisted Phase-2 split identity mismatch: {key}; no overwrite performed.")
        if metadata.get("manifest_sha256") != _file_sha256(manifest_path):
            raise ValueError("Persisted Phase-2 split bytes changed; no overwrite performed.")
        manifest = pd.read_csv(manifest_path, dtype={"cv_fold": "int8"})
        checks = validate_split(raw, y, manifest)
        candidate_audit = pd.DataFrame([metadata["candidate_audit"]])
        return manifest, checks, candidate_audit, {
            **_reuse_provenance(metadata), "this_run_action": "reused_verified_manifest"}
    manifest, audit = _audit_existing_candidate(raw, y, repo_root)
    if manifest is None:
        raise ValueError(
            "No verified existing damage split is available. No new partition or "
            "overwrite performed. Diagnose the existing artifacts/source/target "
            f"identity first: {audit['reason']}"
        )
    manifest = manifest.sort_values("EVENT_ID", kind="stable").reset_index(drop=True)
    manifest["cv_fold"] = manifest.cv_fold.astype("int8")
    checks = validate_split(raw, y, manifest)
    manifest.to_csv(manifest_path, index=False)
    metadata = {
        **identity, "origin": "verified_existing_root_split", "candidate_audit": audit,
        "n_splits": N_SPLITS,
        "existing_split_note": "Existing validated assignments take precedence; their original record ordering is preserved in membership, not recomputed.",
        "manifest_sha256": _file_sha256(manifest_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return manifest, checks, pd.DataFrame([audit]), {
        **_reuse_provenance(metadata), "this_run_action": "copied_verified_root_manifest"}


def compute_coverage(record_metadata, manifest):
    """Return inventory tables, compact summaries, and keyed support metadata.

    Archive inventory is descriptive only. Internal validation support uses the
    respective internal training fold; holdout/application support uses only
    development. Event and distinct-episode counts are supplied together.
    """
    records = _id_table(record_metadata)
    columns = ["EVENT_ID", "EPISODE_ID", "EVENT_TYPE", "WFO", "YEAR"]
    records = records[columns].merge(
        _id_table(manifest)[["EVENT_ID", "part", "cv_fold"]],
        on="EVENT_ID", how="outer", validate="one_to_one", indicator=True,
    )
    if not records._merge.eq("both").all():
        raise ValueError("Coverage inputs have missing or extra EVENT_IDs.")
    records = records.drop(columns="_merge").sort_values("EVENT_ID", kind="stable")
    known = records.part.ne("unlabeled")
    app = records.part.eq("unlabeled")
    dev = records.part.eq("dev")
    hold = records.part.eq("holdout")
    definitions = [
        ("event_type_wfo", ["EVENT_TYPE", "WFO"], 3920, 5.25),
        ("event_type_wfo_year", ["EVENT_TYPE", "WFO", "YEAR"], 15729, 21.06),
    ]
    tables, summary_rows, support_parts = {}, [], []
    for name, group, reference_n, reference_pct in definitions:
        archive = records.groupby(group, dropna=False, observed=True).agg(
            total_events=("EVENT_ID", "size"), total_episodes=("EPISODE_ID", "nunique"),
        )
        labeled = records.loc[known].groupby(group, dropna=False, observed=True).agg(
            labeled_events=("EVENT_ID", "size"), labeled_episodes=("EPISODE_ID", "nunique"),
        )
        unlabeled = records.loc[app].groupby(group, dropna=False, observed=True).agg(
            application_events=("EVENT_ID", "size"), application_episodes=("EPISODE_ID", "nunique"),
        )
        archive = archive.join(labeled).join(unlabeled).fillna(0).astype("int64")
        if archive.total_events.sum() != len(records) or archive.labeled_events.sum() != known.sum():
            raise AssertionError("Archive coverage counts do not reconcile.")
        tables[f"archive_{name}"] = archive.reset_index()
        zero_n = int(archive.loc[archive.labeled_events.eq(0), "application_events"].sum())
        pct = zero_n / int(app.sum()) * 100
        summary_rows.append({
            "context": "archive_inventory_only", "pool": "application", "grouping": name,
            "events": int(app.sum()), "zero_support_events": zero_n,
            "zero_support_pct": pct,
            "low_support_1_to_9_events": int(archive.loc[archive.labeled_events.between(1, 9), "application_events"].sum()),
            "reference_events": reference_n, "reference_pct_rounded": reference_pct,
            "reference_events_agree": zero_n == reference_n,
            "reference_pct_agrees_at_2dp": round(pct, 2) == reference_pct,
        })
        contexts = [("development", "holdout", dev, hold),
                    ("development", "application", dev, app)]
        for fold in range(N_SPLITS):
            va = dev & records.cv_fold.eq(fold)
            contexts.append((f"internal_fold_{fold}", "validation", dev & ~va, va))
        for context, pool, train_mask, evaluation_mask in contexts:
            train_counts = records.loc[train_mask].groupby(group, dropna=False, observed=True).agg(
                train_labeled_events=("EVENT_ID", "size"),
                train_labeled_episodes=("EPISODE_ID", "nunique"),
            )
            evaluation = records.loc[evaluation_mask, ["EVENT_ID", "EPISODE_ID", *group]].merge(
                train_counts.reset_index(), on=group, how="left", validate="many_to_one",
            )
            counts = ["train_labeled_events", "train_labeled_episodes"]
            evaluation[counts] = evaluation[counts].fillna(0).astype("int64")
            evaluation["zero_support"] = evaluation.train_labeled_events.eq(0)
            evaluation["low_support_1_to_9"] = evaluation.train_labeled_events.between(1, 9)
            if len(evaluation) != evaluation_mask.sum() or not evaluation.EVENT_ID.is_unique:
                raise AssertionError("Training-local support join changes event coverage.")
            local_table = evaluation.groupby(group, dropna=False, observed=True).agg(
                evaluation_events=("EVENT_ID", "size"),
                evaluation_episodes=("EPISODE_ID", "nunique"),
                train_labeled_events=("train_labeled_events", "first"),
                train_labeled_episodes=("train_labeled_episodes", "first"),
            ).reset_index()
            tables[f"{context}_{pool}_{name}"] = local_table
            summary_rows.append({
                "context": context, "pool": pool, "grouping": name,
                "events": len(evaluation),
                "zero_support_events": int(evaluation.zero_support.sum()),
                "zero_support_pct": float(evaluation.zero_support.mean() * 100),
                "low_support_1_to_9_events": int(evaluation.low_support_1_to_9.sum()),
            })
            support_parts.append(evaluation[["EVENT_ID", *counts, "zero_support", "low_support_1_to_9"]].assign(
                context=context, pool=pool, grouping=name,
            ))
    support_records = pd.concat(support_parts, ignore_index=True)
    keys = ["EVENT_ID", "context", "pool", "grouping"]
    if support_records.duplicated(keys).any():
        raise AssertionError("Support metadata keys are not unique.")
    return tables, pd.DataFrame(summary_rows), support_records
