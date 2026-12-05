"""Raw-source and target contracts copied selectively from validated Notebook 01.

No cleaned file supplies model records. Raw DataFrames are never changed here.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
import importlib.metadata
import json
import locale
import platform
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

EXPORT_DATES = {2020: "20260323", 2021: "20260323", 2022: "20260625",
                2023: "20260323", 2024: "20260728"}
SOURCE_PATTERN = re.compile(
    r"^StormEvents_details-ftp_v1\.0_d(?P<year>\d{4})_c(?P<created>\d{8})"
    r"(?P<copy_before_csv> \(\d+\))?\.csv(?P<copy_before_gz> \(\d+\))?\.gz$"
)
DAMAGE_PATTERN = re.compile(r"^(?P<amount>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?P<suffix>[A-Za-z]*)$")
USD_MULTIPLIERS = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
REFERENCE_COUNTS = {"all_events": 337951, "known_labels": 263276,
                    "unknown_labels": 74675, "reported_zero": 200072,
                    "reported_positive": 63204}


def find_repo_root(start=None):
    start = Path.cwd() if start is None else Path(start)
    return next(p for p in (start.resolve(), *start.resolve().parents)
                if (p / ".git").exists())


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_original_sources(repo_root):
    """Select exactly one file per intended export, including copy detection."""
    repo_root = Path(repo_root)
    candidates = []
    for path in sorted(repo_root.glob("StormEvents_details-ftp_v1.0_d*.gz")):
        year_token = re.search(r"_d(\d{4})_", path.name)
        if year_token is None or int(year_token[1]) not in EXPORT_DATES:
            continue
        match = SOURCE_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unrecognized raw/copy filename: {path.name}")
        year = int(match["year"])
        candidates.append({"SOURCE_YEAR": year, "SOURCE_FILENAME": path.name,
                           "creation_stamp": match["created"],
                           "download_copy_suffix": (match["copy_before_csv"] or "") +
                                                   (match["copy_before_gz"] or ""),
                           "intended_export": match["created"] == EXPORT_DATES[year]})
    candidate_table = pd.DataFrame(candidates)
    if candidate_table.empty:
        raise FileNotFoundError("No original NOAA details exports found.")
    annual, inventory_rows, schema_rows, provenance_rows = {}, [], [], []
    reference_columns = None
    for year in sorted(EXPORT_DATES):
        selected = candidate_table.loc[candidate_table.SOURCE_YEAR.eq(year) &
                                       candidate_table.intended_export]
        if len(selected) != 1:
            raise ValueError(f"{year}: expected exactly one intended export: {selected.to_dict('records')}")
        path = repo_root / selected.iloc[0].SOURCE_FILENAME
        frame = pd.read_csv(path, compression="gzip", low_memory=False)
        if reference_columns is None:
            reference_columns = frame.columns.tolist()
        if frame.columns.tolist() != reference_columns or len(frame.columns) != 51:
            raise ValueError(f"Unexpected 51-column schema/order in {path.name}")
        if frame.YEAR.isna().any() or not frame.YEAR.eq(year).all():
            raise ValueError(f"Missing or contradictory YEAR in {path.name}")
        digest = file_sha256(path)
        annual[year] = frame
        inventory_rows.append({"SOURCE_YEAR": year, "SOURCE_FILENAME": path.name,
                               "SOURCE_SHA256": digest, "rows": len(frame),
                               "columns": len(frame.columns),
                               "SOURCE_CREATION_DATE": EXPORT_DATES[year],
                               "ordered_columns_json": json.dumps(reference_columns)})
        schema_rows.extend({"SOURCE_YEAR": year, "position": i, "column": c,
                            "dtype": str(frame[c].dtype), "missing": int(frame[c].isna().sum())}
                           for i, c in enumerate(frame.columns))
        provenance_rows.append(frame[["EVENT_ID"]].assign(
            SOURCE_YEAR=year, SOURCE_FILENAME=path.name, SOURCE_SHA256=digest,
            SOURCE_CREATION_DATE=EXPORT_DATES[year], SOURCE_DATA_ROW=np.arange(1, len(frame) + 1)))
    raw = pd.concat(annual.values(), ignore_index=True)
    if raw.EVENT_ID.isna().any() or not raw.EVENT_ID.is_unique or raw.EPISODE_ID.isna().any():
        raise ValueError("EVENT_ID must be unique/nonmissing; EPISODE_ID must be nonmissing.")
    provenance = pd.concat(provenance_rows, ignore_index=True).set_index("EVENT_ID")
    assert raw.EVENT_ID.tolist() == provenance.index.tolist()
    return raw, annual, pd.DataFrame(inventory_rows), pd.DataFrame(schema_rows), provenance, candidate_table


def parse_validated_damage(value):
    """Notebook 01 Decimal/suffix semantics; unsupported present values raise."""
    if not isinstance(value, str):
        raise TypeError(f"Non-string property-damage value: {value!r}")
    match = DAMAGE_PATTERN.fullmatch(value)
    if match is None or match["suffix"] not in USD_MULTIPLIERS:
        raise ValueError(f"Unsupported property-damage value: {value!r}")
    amount = Decimal(match["amount"])
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"Invalid property-damage amount: {value!r}")
    result = float(amount * USD_MULTIPLIERS[match["suffix"]])
    if not np.isfinite(result):
        raise ValueError(f"Property-damage value overflows float64: {value!r}")
    return result


def define_target(raw):
    """Return separate EVENT_ID-keyed USD/y table, parser audit and references."""
    original = raw.DAMAGE_PROPERTY
    missing = original.isna()
    observed = original.loc[~missing]
    if not observed.map(lambda v: isinstance(v, str)).all():
        raise TypeError("Non-string target values found; inspect before parsing.")
    text = observed.str.strip()
    lookup, failures = {}, []
    for value in text.unique():
        try:
            lookup[value] = parse_validated_damage(value)
        except (ValueError, TypeError) as error:
            failures.append({"raw_value": value, "records": int(text.eq(value).sum()), "error": str(error)})
    if failures:
        raise ValueError("Present target values failed parsing (not converted to missing):\n" +
                         pd.DataFrame(failures).to_string(index=False))
    usd = pd.Series(np.nan, index=raw.index, dtype="float64", name="DAMAGE_PROPERTY_USD")
    usd.loc[~missing] = text.map(lookup)
    y = pd.Series(pd.NA, index=raw.index, dtype="Int8", name="PROPERTY_DAMAGE_BINARY")
    y.loc[usd.eq(0)] = 0
    y.loc[usd.gt(0)] = 1
    assert usd.isna().equals(missing) and y.isna().equals(missing)
    labels = pd.DataFrame({"EVENT_ID": raw.EVENT_ID, "DAMAGE_PROPERTY_USD": usd,
                           "PROPERTY_DAMAGE_BINARY": y}).set_index("EVENT_ID")
    counts = {"all_events": len(raw), "known_labels": int(y.notna().sum()),
              "unknown_labels": int(y.isna().sum()), "reported_zero": int(y.eq(0).sum()),
              "reported_positive": int(y.eq(1).sum())}
    comparison = pd.DataFrame({"computed": counts, "phase1_reference": REFERENCE_COUNTS})
    comparison["difference"] = comparison.computed - comparison.phase1_reference
    comparison["agrees"] = comparison.difference.eq(0)
    suffixes = text.str.extract(DAMAGE_PATTERN)["suffix"].value_counts(dropna=False)
    parser_audit = pd.DataFrame({"suffix": suffixes.index, "records": suffixes.values})
    parser_audit["parse_failures"] = 0
    parser_audit["surrounding_whitespace_records_total"] = int(observed.ne(text).sum())
    return labels, parser_audit, comparison


def runtime_metadata():
    packages = ["pandas", "numpy", "scipy", "scikit-learn", "nbformat", "nbclient",
                "ipykernel", "jupyter-client"]
    return {"interpreter": sys.executable, "python": platform.python_version(),
            "platform": platform.platform(), "LC_TIME": locale.setlocale(locale.LC_TIME),
            "packages": {p: importlib.metadata.version(p) for p in packages},
            "seeds": {"outer_StratifiedGroupKFold": 42, "inner_StratifiedGroupKFold": 42},
            "task": "Retrospective binary imputation of unknown historical property-damage labels"}


def write_csv_gz(frame, path, index=False):
    """Stable gzip timestamp; preserve row order and full numeric precision."""
    frame.to_csv(path, index=index, compression={"method": "gzip", "mtime": 0})


def schema_for(frame, artifact, index=False):
    data = frame.reset_index() if index else frame
    return pd.DataFrame([{"artifact": artifact, "position": i, "column": c,
                          "dtype": str(data[c].dtype), "missing": int(data[c].isna().sum())}
                         for i, c in enumerate(data.columns)])
