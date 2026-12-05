"""Preserve completed base fits while splitting their reserved decision pool.

Only historical ``threshold`` episodes may become calibration/threshold rows.
These helpers fit no model and never consult outer validation labels to assign
training roles. The smoke selector is an explicit technical coverage sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phase2_features import WIND_EVENTS
from phase3_data import grouped_folds


def _keyed_roles(table):
    if not isinstance(table, pd.DataFrame):
        raise TypeError("Historical roles must be a DataFrame keyed by EVENT_ID.")
    frame = table.set_index("EVENT_ID") if "EVENT_ID" in table.columns else table.copy()
    if frame.index.name != "EVENT_ID" or frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("Role EVENT_IDs must be complete, unique and explicitly named.")
    if not {"EPISODE_ID", "procedure_role"}.issubset(frame):
        raise ValueError("Role table needs EPISODE_ID and procedure_role.")
    return frame


def _outer_training_ids(data, outer_fold):
    if type(outer_fold) is not int or outer_fold not in range(5):
        raise ValueError("outer_fold must be one of the five stored folds 0..4.")
    manifest = data.manifest
    if (manifest.index.name != "EVENT_ID" or manifest.index.hasnans
            or not manifest.index.is_unique):
        raise ValueError("Manifest needs complete unique EVENT_IDs.")
    dev = manifest.part.eq("dev")
    if set(manifest.loc[dev, "cv_fold"].unique()) != set(range(5)):
        raise ValueError("All five stored development folds are required.")
    train_ids = manifest.index[dev & manifest.cv_fold.ne(outer_fold)]
    validation_ids = manifest.index[dev & manifest.cv_fold.eq(outer_fold)]
    train_groups = data.metadata.loc[train_ids, "EPISODE_ID"]
    validation_groups = data.metadata.loc[validation_ids, "EPISODE_ID"]
    if train_groups.isna().any() or validation_groups.isna().any():
        raise ValueError("Complete EPISODE_ID metadata is required.")
    if set(train_groups) & set(validation_groups):
        raise ValueError("Episodes overlap across stored outer train/validation.")
    return train_ids


def validate_reserved_roles(data, roles, outer_fold, historical_roles=None):
    """Verify exact outer coverage, episode isolation and immutable base IDs."""
    roles = _keyed_roles(roles)
    train_ids = _outer_training_ids(data, outer_fold)
    if len(roles) != len(train_ids) or set(roles.index) != set(train_ids):
        raise ValueError("Roles must cover exactly the stored outer-training EVENT_IDs.")
    expected_groups = data.metadata.loc[roles.index, "EPISODE_ID"]
    if roles.EPISODE_ID.isna().any() or not roles.EPISODE_ID.eq(expected_groups).all():
        raise ValueError("Role EPISODE_IDs disagree with EVENT_ID-keyed metadata.")
    if roles.procedure_role.isna().any() or set(roles.procedure_role.unique()) != {"base", "calibration", "threshold"}:
        raise ValueError("Exactly base/calibration/threshold roles are required.")
    if roles.groupby("EPISODE_ID").procedure_role.nunique().gt(1).any():
        raise ValueError("An episode crosses base/calibration/threshold roles.")
    y = data.labels.loc[roles.index]
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Only known binary outer-training labels may receive roles.")
    for role in ("base", "calibration", "threshold"):
        if set(y.loc[roles.procedure_role.eq(role)].unique()) != {0, 1}:
            raise ValueError(f"Both classes are required in {role}.")
    if "historical_role" not in roles or roles.historical_role.isna().any():
        raise ValueError("Historical roles must remain attached as audit metadata.")
    if not roles.historical_role.isin(["base", "threshold"]).all():
        raise ValueError("Only historical base/threshold roles are supported.")
    if not np.array_equal(roles.procedure_role.eq("base").to_numpy(dtype=bool),
                          roles.historical_role.eq("base").to_numpy(dtype=bool)):
        raise ValueError("Historical base EVENT_IDs changed.")
    if not np.array_equal(roles.procedure_role.isin(["calibration", "threshold"]).to_numpy(dtype=bool),
                          roles.historical_role.eq("threshold").to_numpy(dtype=bool)):
        raise ValueError("Calibration/threshold union differs from historical reserved IDs.")
    if historical_roles is not None:
        historical = _keyed_roles(historical_roles)
        if len(historical) != len(roles) or set(historical.index) != set(roles.index):
            raise ValueError("Historical and current outer-training populations differ.")
        prior = historical.procedure_role.reindex(roles.index)
        if not roles.historical_role.eq(prior).all():
            raise ValueError("Attached historical roles differ from their saved assignments.")
    return True


def split_reserved_roles(data, historical_roles, outer_fold, seed=None):
    """Split only the historical reserved pool using two grouped stratified folds.

    Seed defaults to ``43000 + outer_fold``. Sorting reserved EVENT_IDs makes
    membership independent of CSV row order. Base IDs stay exactly unchanged.
    Grouping makes event fractions approximately, rather than exactly, half.
    """
    train_ids = _outer_training_ids(data, outer_fold)
    historical = _keyed_roles(historical_roles)
    if len(historical) != len(train_ids) or set(historical.index) != set(train_ids):
        raise ValueError("Historical assignments must cover exactly the stored outer training.")
    historical = historical.reindex(train_ids)
    if (historical.procedure_role.isna().any()
            or set(historical.procedure_role.unique()) != {"base", "threshold"}):
        raise ValueError("Historical procedure needs exactly base and threshold roles.")
    if not historical.EPISODE_ID.eq(data.metadata.loc[train_ids, "EPISODE_ID"]).all():
        raise ValueError("Historical EPISODE_IDs disagree with EVENT_ID metadata.")
    if historical.groupby("EPISODE_ID").procedure_role.nunique().gt(1).any():
        raise ValueError("An episode crosses historical base/threshold roles.")
    reserved_ids = historical.index[historical.procedure_role.eq("threshold")].sort_values()
    reserved_y = data.labels.loc[reserved_ids]
    reserved_groups = data.metadata.loc[reserved_ids, "EPISODE_ID"]
    local_seed = 43000 + outer_fold if seed is None else seed
    if type(local_seed) is not int or local_seed < 0:
        raise ValueError("Role seed must be a nonnegative integer.")
    folds = grouped_folds(reserved_y, reserved_groups, n_splits=2, seed=local_seed)
    result = pd.DataFrame({"EPISODE_ID": historical.EPISODE_ID,
                           "historical_role": historical.procedure_role,
                           "procedure_role": historical.procedure_role.copy()})
    result.loc[reserved_ids[folds[0][1]], "procedure_role"] = "calibration"
    result.loc[reserved_ids[folds[1][1]], "procedure_role"] = "threshold"
    validate_reserved_roles(data, result, outer_fold, historical_roles=historical)
    return result


def select_smoke_ids(data, roles_byfold, max_events=4000, seed=42):
    """Choose shared whole development episodes with explicit technical guards.

    Every outer fold keeps >=50 events and >=5 per class in each training role
    and in validation. Every base role keeps >=10 distinct measured MG and MS
    donor episodes. EG/ES recipients are represented in each role/validation.
    These smoke guards do not replace the full-run isotonic sample-size guard.
    No full-mode caller should use this explicitly named sampling helper.
    """
    if type(max_events) is not int or max_events <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Smoke budget must be positive and seed nonnegative integers.")
    if set(roles_byfold) != set(range(5)):
        raise ValueError("Smoke selection requires role assignments for all five outer folds.")
    for fold in range(5):
        validate_reserved_roles(data, roles_byfold[fold], fold)
    dev_ids = data.manifest.index[data.manifest.part.eq("dev")]
    episodes = data.metadata.loc[dev_ids, "EPISODE_ID"]
    y = data.labels.loc[dev_ids]
    if episodes.isna().any() or y.isna().any():
        raise ValueError("Smoke development episodes and labels must be complete.")
    episode_sizes = episodes.value_counts()
    rng = np.random.default_rng(seed)
    selected = set()
    kind = data.wind.loc[dev_ids, "__WIND_MAGNITUDE_TYPE"]
    estimated_masked = data.wind.loc[dev_ids, "__WIND_ESTIMATE_MASKED"]
    wind = data.features.loc[dev_ids, "EVENT_TYPE"].isin(WIND_EVENTS)
    amount = data.features.loc[dev_ids, "WIND_KT"]
    measured = wind & amount.notna() & np.isfinite(amount) & amount.gt(0)
    selected_size = 0

    def protect(mask, context, min_events=0, min_episodes=0):
        nonlocal selected_size
        eligible = episodes.loc[mask.fillna(False)].value_counts()
        if eligible.sum() < min_events or len(eligible) < min_episodes:
            raise ValueError(f"{context}: complete development cannot supply smoke coverage.")
        covered = eligible.loc[eligible.index.isin(selected)]
        events, groups = int(covered.sum()), len(covered)
        if events >= min_events and groups >= min_episodes:
            return
        remaining = eligible.loc[~eligible.index.isin(selected)]
        # Prefer smaller whole episodes, with deterministic seeded tie order.
        shuffled = rng.permutation(remaining.index.to_numpy())
        candidates = sorted(shuffled, key=lambda group: episode_sizes.loc[group])
        for group in candidates:
            size = int(episode_sizes.loc[group])
            if selected_size + size > max_events:
                continue
            selected.add(group)
            selected_size += size
            events += int(eligible.loc[group])
            groups += 1
            if events >= min_events and groups >= min_episodes:
                return
        raise ValueError(f"{context}: whole-episode smoke coverage exceeds max_events={max_events}; increase the explicit budget.")

    for fold in range(5):
        role = roles_byfold[fold].procedure_role.reindex(dev_ids)
        masks = {name: role.eq(name) for name in ("base", "calibration", "threshold")}
        masks["validation"] = data.manifest.loc[dev_ids, "cv_fold"].eq(fold)
        for name, mask in masks.items():
            protect(mask, f"fold {fold}/{name}/events", min_events=50, min_episodes=2)
            for label in (0, 1):
                protect(mask & y.eq(label), f"fold {fold}/{name}/class {label}", min_events=5)
            for estimate in ("EG", "ES"):
                protect(mask & wind & kind.eq(estimate) & estimated_masked,
                        f"fold {fold}/{name}/{estimate} recipient", min_events=1)
        for donor in ("MG", "MS"):
            protect(masks["base"] & measured & kind.eq(donor),
                    f"fold {fold}/base/{donor} measured donors", min_episodes=10)
    for group in rng.permutation(episode_sizes.index[~episode_sizes.index.isin(selected)].to_numpy()):
        size = int(episode_sizes.loc[group])
        if selected_size + size <= max_events:
            selected.add(group)
            selected_size += size
    ids = dev_ids[episodes.isin(selected)]
    if len(ids) > max_events or not ids.is_unique:
        raise AssertionError("Smoke selector violated its explicit event budget/identity.")
    return ids
