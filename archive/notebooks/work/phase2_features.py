"""Deterministic, target-free feature policy for the NOAA Phase-2 notebook.

No operation in this module estimates a statistic from the archive. Statistical
imputation and category vocabularies belong exclusively to training folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


DATETIME_FORMAT = "%d-%b-%y %H:%M:%S"
FEATURE_IMPLEMENTATION_VERSION = "phase2-12-20-30-wind-training-medians-v1"
ENGINEERING_PARAMETERS = {
    "datetime_format": DATETIME_FORMAT,
    "timezone_handling": "reported wall-clock datetimes, no UTC/DST conversion; CZ_TIMEZONE is categorical",
    "clock_hour_representation": "hour + minute/60 + second/3600",
    "weekday_representation": "Monday=0 through Sunday=6; weekend is Saturday/Sunday",
    "cyclic_encoding": False,
    "earth_radius_km": 6371.0088,
    "applicable_measurement_missing_policy": "raise with EVENT_ID examples; never replace applicable unknowns by structural zero",
    "structural_measurement_fill": 0.0,
    "missing_wind_magnitude_type": "raise with EVENT_ID examples; never eligible as a measured donor",
    "non_wind_magnitude_type": "NOT_APPLICABLE",
    "estimated_wind_representation": "EG/ES amounts deliberately masked in deterministic WIND_KT; training-only measured-donor replacement in pipeline",
    "season": "Winter=December-February; Spring=March-May; Summer=June-August; Autumn=September-November",
    "coordinate_missingness": "COORDS_MISSING=1 if any of four original coordinates is missing; otherwise 0",
    "geographic_key": "STATE|CZ_TYPE|CZ_FIPS zero-padded to 3 digits; incomplete key remains missing",
    "numeric_feature_dtype": "float64",
}
WIND_EVENTS = (
    "Thunderstorm Wind", "High Wind", "Strong Wind", "Marine Thunderstorm Wind",
    "Marine High Wind", "Marine Strong Wind",
)
HAIL_EVENTS = ("Hail", "Marine Hail")
COORDINATE_COLUMNS = ["BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON"]
SPATIAL_COLUMNS = COORDINATE_COLUMNS + ["ENDPOINT_DISPLACEMENT_KM"]
WIND_METADATA_COLUMNS = [
    "__WIND_MAGNITUDE_TYPE", "__WIND_ESTIMATE_MASKED", "__WIND_ORIGINAL_MISSING",
]
FEATURE_INPUT_COLUMNS = [
    "EVENT_TYPE", "STATE", "WFO", "CZ_TYPE", "CZ_TIMEZONE", "YEAR", "CZ_FIPS",
    "BEGIN_DATE_TIME", "END_DATE_TIME", "BEGIN_YEARMONTH", "BEGIN_DAY", "BEGIN_TIME",
    "END_YEARMONTH", "END_DAY", "END_TIME", "INJURIES_DIRECT", "INJURIES_INDIRECT",
    "DEATHS_DIRECT", "DEATHS_INDIRECT", "SOURCE", "MAGNITUDE", "MAGNITUDE_TYPE",
    "TOR_LENGTH", "TOR_WIDTH", "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON",
]
A_CAT = ["EVENT_TYPE", "STATE", "WFO", "CZ_TYPE", "CZ_TIMEZONE", "GEO_KEY", "SEASON"]
A_NUM = ["YEAR", "MONTH", "WEEKDAY", "IS_WEEKEND", "START_HOUR"]
B_EXTRA = [
    "TOTAL_INJURIES", "TOTAL_DEATHS", "ANY_INJURY", "ANY_DEATH", "DURATION_H", "END_HOUR",
    "HAIL_IN", "WIND_KT",
]
C_BLOCKS = {
    "reporting_context": ["SOURCE", "MAGNITUDE_TYPE"],
    "tornado_geometry": ["TOR_LENGTH", "TOR_WIDTH"],
    "original_endpoint_coordinates": ["BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON"],
    "endpoint_displacement": ["ENDPOINT_DISPLACEMENT_KM"],
    "spatial_availability": ["COORDS_MISSING"],
}
FEATURE_SETS = {
    "A": {"categorical": A_CAT.copy(), "numeric": A_NUM.copy()},
    "B": {"categorical": A_CAT.copy(), "numeric": A_NUM + B_EXTRA},
    "C": {
        "categorical": A_CAT + ["SOURCE", "MAGNITUDE_TYPE"],
        "numeric": A_NUM + B_EXTRA + [
            "TOR_LENGTH", "TOR_WIDTH", "BEGIN_LAT", "BEGIN_LON", "END_LAT", "END_LON",
            "ENDPOINT_DISPLACEMENT_KM", "COORDS_MISSING",
        ],
    },
}
FORBIDDEN_X = {
    "DAMAGE_PROPERTY", "DAMAGE_PROPERTY_USD", "PROPERTY_DAMAGE_BINARY", "DAMAGE_CROPS",
    "DAMAGE_CROPS_USD", "TOR_F_SCALE", "EVENT_NARRATIVE", "EPISODE_NARRATIVE",
    "FLOOD_CAUSE", "EVENT_ID", "EPISODE_ID", "MISSING_DAMAGE", "P_MISSING_DAMAGE_OOF",
    "WIND_KT_MEASURED", "WIND_KT_ESTIMATED", "MAGNITUDE_TYPE_MEASURED",
    *WIND_METADATA_COLUMNS,
}


def feature_columns(set_name):
    """Return the explicit, ordered categorical-then-numeric allowlist."""
    config = FEATURE_SETS[set_name]
    return config["categorical"] + config["numeric"]


def validate_policy_features(features, policy=None):
    sets = {name: set(feature_columns(name)) for name in FEATURE_SETS}
    assert sets["A"] < sets["B"] < sets["C"]
    for name, config in FEATURE_SETS.items():
        assert not set(config["categorical"]) & set(config["numeric"])
        assert len(feature_columns(name)) == len(sets[name])
        assert len(feature_columns(name)) == {"A": 12, "B": 20, "C": 30}[name]
        assert not sets[name] & FORBIDDEN_X
    assert features.columns.tolist() == feature_columns("C")
    if policy is not None:
        model = policy.loc[policy["entity"].eq("model")]
        assert model["column"].is_unique
        for name in FEATURE_SETS:
            selected = model.loc[model["set_" + name], "column"].tolist()
            assert selected == feature_columns(name)
        assert model["column"].tolist() == feature_columns("C")
    return True


def _validate_feature_input(raw_feature_input):
    if raw_feature_input.columns.tolist() != FEATURE_INPUT_COLUMNS:
        raise ValueError("Supply exactly the ordered FEATURE_INPUT_COLUMNS allowlist.")
    if (raw_feature_input.index.name != "EVENT_ID" or
            raw_feature_input.index.hasnans or not raw_feature_input.index.is_unique):
        raise ValueError("Feature input requires a unique, complete, named EVENT_ID index.")


def make_wind_metadata(raw_feature_input):
    """Return separate, deterministic processing metadata keyed by EVENT_ID.

    These columns are not model features. Join them one-to-one to a pipeline's
    input after selecting its declared feature set. The original estimated
    amounts stay exclusively in the original NOAA data, never in this table.
    """
    _validate_feature_input(raw_feature_input)
    wind = raw_feature_input["EVENT_TYPE"].isin(WIND_EVENTS)
    raw_type = raw_feature_input["MAGNITUDE_TYPE"]
    for description, bad in [
        ("missing wind reporting type", wind & raw_type.isna()),
        ("unexpected wind reporting type", wind & raw_type.notna() & ~raw_type.isin(["EG", "MG", "ES", "MS"])),
    ]:
        if bad.any():
            raise ValueError(f"{description}: {int(bad.sum())} records; examples "
                             f"EVENT_ID={raw_feature_input.index[bad].tolist()[:8]}. "
                             "Investigate unexpected input; it cannot supply measured donors.")
    metadata = pd.DataFrame(index=raw_feature_input.index)
    metadata["__WIND_MAGNITUDE_TYPE"] = raw_type.astype("object").where(wind, "NOT_APPLICABLE")
    metadata["__WIND_ESTIMATE_MASKED"] = (wind & raw_type.isin(["EG", "ES"])).astype(bool)
    metadata["__WIND_ORIGINAL_MISSING"] = (wind & raw_feature_input["MAGNITUDE"].isna()).astype(bool)
    return metadata[WIND_METADATA_COLUMNS]


def engineer_features(raw_feature_input):
    """Return (features, audit), preserving the supplied EVENT_ID index.

    Supply exactly FEATURE_INPUT_COLUMNS. IDs, labels, damage amounts,
    narratives and audit metadata are deliberately unavailable to this function.
    Invalid observed inputs stop execution rather than being silently erased.
    """
    _validate_feature_input(raw_feature_input)
    source = raw_feature_input.copy(deep=True)
    x = pd.DataFrame(index=source.index)
    audit = []

    def record(check, mask, note, applicable=None):
        mask = pd.Series(mask, index=source.index).fillna(False).astype(bool)
        audit.append({"check": check, "count": int(mask.sum()),
                      "denominator": len(source) if applicable is None else int(applicable.sum()),
                      "example_EVENT_IDs": source.index[mask].tolist()[:8], "interpretation": note})
        return mask

    def fail(check, mask, note, applicable=None):
        found = record(check, mask, note, applicable)
        if found.any():
            raise ValueError(f"{check}: {int(found.sum())} records; examples "
                             f"EVENT_ID={source.index[found].tolist()[:8]}. {note}")

    def numeric(name):
        values = pd.to_numeric(source[name], errors="coerce").astype("float64")
        fail(name + ": invalid observed numeric", source[name].notna() & (values.isna() | ~np.isfinite(values)),
             "Observed non-numeric/non-finite values require investigation; raw values are unchanged.")
        return values

    # Categories remain textual; vocabularies are learned later inside each fit.
    for name in ["EVENT_TYPE", "STATE", "WFO", "CZ_TYPE", "CZ_TIMEZONE", "SOURCE"]:
        x[name] = source[name].astype("object").where(source[name].notna(), np.nan)
    year = numeric("YEAR")
    fail("YEAR: non-integral", year.notna() & year.mod(1).ne(0), "Calendar year must be integral.")
    x["YEAR"] = year
    fips = numeric("CZ_FIPS")
    fail("CZ_FIPS: invalid code", fips.notna() & (fips.mod(1).ne(0) | ~fips.between(0, 999)),
         "County/zone FIPS is a three-digit code, never a metric measurement.")
    geo_parts = pd.DataFrame({"STATE": source["STATE"], "CZ_TYPE": source["CZ_TYPE"],
                              "FIPS": fips.astype("Int64").astype("string").str.zfill(3)})
    complete_geo = geo_parts.notna().all(axis=1)
    x["GEO_KEY"] = (geo_parts["STATE"].astype("string") + "|" +
                    geo_parts["CZ_TYPE"].astype("string") + "|" + geo_parts["FIPS"]).astype("object")
    x.loc[~complete_geo, "GEO_KEY"] = np.nan
    record("GEO_KEY: missing component", ~complete_geo, "Incomplete geographic keys remain missing.")

    dates = {}
    for endpoint in ["BEGIN", "END"]:
        name = endpoint + "_DATE_TIME"
        raw = source[name]
        parsed = pd.to_datetime(raw, format=DATETIME_FORMAT, exact=True, errors="coerce")
        record(name + ": missing input", raw.isna(), "Missing input differs from an observed parsing error.")
        fail(name + ": observed parsing failure", raw.notna() & parsed.isna(),
             "Expected %d-%b-%y %H:%M:%S; no repair, UTC conversion or DST shift is applied.")
        literal_bad = raw.notna() & ~raw.astype("string").str.fullmatch(
            r"\d{2}-[A-Z]{3}-\d{2} \d{2}:\d{2}:\d{2}", na=False)
        fail(name + ": literal format mismatch", literal_bad, "Observed strings must use the validated literal format.")
        ym, day, hhmm = [numeric(endpoint + "_" + suffix) for suffix in ["YEARMONTH", "DAY", "TIME"]]
        fail(endpoint + ": invalid YYYYMM", ym.notna() & (ym.mod(1).ne(0) | ~ym.mod(100).between(1, 12)),
             "Invalid observed date component.")
        fail(endpoint + ": invalid HHMM", hhmm.notna() & (
            hhmm.mod(1).ne(0) | ~hhmm.between(0, 2359) | ~hhmm.mod(100).between(0, 59)),
             "HHMM is parsed as clock notation and is not a metric feature.")
        complete_date = ym.notna() & day.notna()
        calendar = pd.to_datetime({"year": ym.floordiv(100), "month": ym.mod(100), "day": day}, errors="coerce")
        fail(endpoint + ": invalid calendar component", complete_date & (
            day.mod(1).ne(0) | calendar.isna() | calendar.dt.day.ne(day) |
            calendar.dt.month.ne(ym.mod(100)) | calendar.dt.year.ne(ym.floordiv(100))),
             "Invalid observed calendar date; no clipping or repair.")
        for suffix, component, extracted in [
            ("YEARMONTH", ym, parsed.dt.year * 100 + parsed.dt.month),
            ("DAY", day, parsed.dt.day), ("TIME", hhmm, parsed.dt.hour * 100 + parsed.dt.minute),
        ]:
            record(endpoint + "_" + suffix + ": missing input", component.isna(), "Missing components are audited separately.")
            comparable = parsed.notna() & component.notna()
            fail(endpoint + ": string/component " + suffix + " disagreement",
                 comparable & component.ne(extracted), "Compare only available components with parsed full datetimes.")
        dates[endpoint] = parsed
    begin, end = dates["BEGIN"], dates["END"]
    fail("YEAR: begin datetime disagreement", year.notna() & begin.notna() & year.ne(begin.dt.year),
         "The reported YEAR must agree with the beginning datetime.")
    x["MONTH"] = begin.dt.month.astype("float64")
    x["SEASON"] = begin.dt.month.map({
        12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn",
    }).astype("object")
    x["WEEKDAY"] = begin.dt.day_of_week.astype("float64")
    x["IS_WEEKEND"] = x["WEEKDAY"].ge(5).astype("float64").where(begin.notna())
    x["START_HOUR"] = begin.dt.hour + begin.dt.minute / 60 + begin.dt.second / 3600
    x["END_HOUR"] = end.dt.hour + end.dt.minute / 60 + end.dt.second / 3600
    x["DURATION_H"] = (end - begin).dt.total_seconds() / 3600
    fail("DURATION_H: negative", x["DURATION_H"].lt(0), "Negative duration requires investigation, never clipping to zero.")
    record("DURATION_H: zero", x["DURATION_H"].eq(0), "Valid instantaneous/resolution-limited events remain zero.")
    record("DURATION_H: above 24 hours", x["DURATION_H"].gt(24), "Persistent events remain unchanged, including month/year crossings.")
    for kind, direct, indirect, any_name in [
        ("TOTAL_INJURIES", "INJURIES_DIRECT", "INJURIES_INDIRECT", "ANY_INJURY"),
        ("TOTAL_DEATHS", "DEATHS_DIRECT", "DEATHS_INDIRECT", "ANY_DEATH"),
    ]:
        components = pd.DataFrame({name: numeric(name) for name in [direct, indirect]})
        for name in components:
            fail(name + ": invalid count", components[name].notna() & (
                components[name].lt(0) | components[name].mod(1).ne(0)), "Counts must be non-negative integers.")
            record(name + ": missing component", components[name].isna(), "A missing component makes the total and any flag unknown.")
        x[kind] = components.sum(axis=1, skipna=False)
        x[any_name] = x[kind].gt(0).astype("float64").where(x[kind].notna())

    wind = source["EVENT_TYPE"].isin(WIND_EVENTS)
    hail = source["EVENT_TYPE"].isin(HAIL_EVENTS)
    tornado = source["EVENT_TYPE"].eq("Tornado")
    magnitude = numeric("MAGNITUDE")
    for name, applicable, values in [
        ("WIND_KT", wind, magnitude), ("HAIL_IN", hail, magnitude),
        ("TOR_LENGTH", tornado, numeric("TOR_LENGTH")),
        ("TOR_WIDTH", tornado, numeric("TOR_WIDTH")),
    ]:
        fail(name + ": missing applicable value", applicable & values.isna(),
             "Unexpected applicable missingness must be investigated; it cannot become a structural zero.", applicable)
        fail(name + ": non-positive applicable value", applicable & values.le(0),
             "Applicable values are expected to be strictly positive in this validated snapshot; no deletion or rewriting.", applicable)
        record(name + ": complete positive applicable values", applicable & values.gt(0),
               "Checked before deliberate EG/ES masking; other event types receive structural zero.", applicable)
        x[name] = values.where(applicable, 0.0)
    record("WIND_KT: observed values below 10 knots", wind & magnitude.lt(10),
           "Raw observations retained; EG/ES model amounts follow the same masking/replacement rule as other estimates.", wind)
    raw_type = source["MAGNITUDE_TYPE"]
    fail("MAGNITUDE_TYPE: missing within wind", wind & raw_type.isna(),
         "Unexpected missing wind types require investigation; never reinterpret as measured donors.", wind)
    fail("MAGNITUDE_TYPE: unexpected wind category", wind & raw_type.notna() & ~raw_type.isin(["EG", "MG", "ES", "MS"]),
         "Preserve EG/MG/ES/MS as separate unordered categories.", wind)
    x["MAGNITUDE_TYPE"] = raw_type.astype("object").where(wind, "NOT_APPLICABLE")
    record("MAGNITUDE_TYPE: observed outside wind", ~wind & raw_type.notna(),
           "Raw values remain intact; the wind reporting-type model feature is structurally NOT_APPLICABLE.")
    wind_metadata = make_wind_metadata(source)
    estimated = wind_metadata["__WIND_ESTIMATE_MASKED"]
    x.loc[estimated, "WIND_KT"] = np.nan
    record("WIND_KT: deliberately masked EG/ES amount", estimated,
           "Present original estimates are excluded as inputs/donors; replace only inside each training-fitted pipeline.", wind)
    record("WIND_KT: originally missing applicable amount", wind_metadata["__WIND_ORIGINAL_MISSING"],
           "Original measurement gaps are distinct from deliberate estimate masking.", wind)

    for name in COORDINATE_COLUMNS:
        values = numeric(name)
        limit = 90 if name.endswith("LAT") else 180
        fail(name + ": outside global coordinate domain", values.notna() & ~values.between(-limit, limit),
             "Use the global geographic domain, including territories and the Pacific; no continental-US filter.")
        x[name] = values
        record(name + ": missing original coordinate", values.isna(), "Coordinates remain missing before training-fold imputation.")
    full_endpoints = x[COORDINATE_COLUMNS].notna().all(axis=1)
    lat1, lon1, lat2, lon2 = [np.radians(x.loc[full_endpoints, name].to_numpy()) for name in COORDINATE_COLUMNS]
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distance = ENGINEERING_PARAMETERS["earth_radius_km"] * 2 * np.arctan2(np.sqrt(np.clip(hav, 0, 1)), np.sqrt(np.clip(1 - hav, 0, 1)))
    x["ENDPOINT_DISPLACEMENT_KM"] = np.nan
    x.loc[full_endpoints, "ENDPOINT_DISPLACEMENT_KM"] = distance
    record("ENDPOINT_DISPLACEMENT_KM: missing original endpoint", ~full_endpoints,
           "No distance is computed from imputed coordinates; this is endpoint separation, not measured path length.")
    record("ENDPOINT_DISPLACEMENT_KM: true zero", full_endpoints & x["ENDPOINT_DISPLACEMENT_KM"].eq(0),
           "Identical complete original endpoints imply a genuine zero distance.")
    x["COORDS_MISSING"] = (~full_endpoints).astype("float64")
    record("COORDS_MISSING: any original coordinate absent", ~full_endpoints,
           "One shared indicator covers any missing member of the four original coordinates before imputation.")
    for name in FEATURE_SETS["C"]["numeric"]:
        x[name] = x[name].astype("float64")
    x = x[feature_columns("C")]
    pd.testing.assert_frame_equal(source, raw_feature_input)
    assert x.index.equals(source.index)
    validate_policy_features(x)
    return x, pd.DataFrame(audit)


def build_policy(raw, features, known_mask):
    """Document every original field and every actual model feature separately.

    Availability percentages are descriptive only, with explicit denominators;
    no eligibility, vocabulary, support flag or target-rate decision uses them.
    """
    assert raw.index.equals(features.index) and raw.index.equals(known_mask.index)
    assert raw.shape[1] == 51
    known_mask = known_mask.astype(bool)
    origin = {
        "GEO_KEY": "STATE × CZ_TYPE × zero-padded CZ_FIPS",
        "SEASON": "Validated BEGIN_DATE_TIME month; DJF Winter, MAM Spring, JJA Summer, SON Autumn",
        "MONTH": "BEGIN_DATE_TIME", "WEEKDAY": "BEGIN_DATE_TIME", "IS_WEEKEND": "BEGIN_DATE_TIME",
        "START_HOUR": "BEGIN_DATE_TIME", "END_HOUR": "END_DATE_TIME",
        "DURATION_H": "END_DATE_TIME - BEGIN_DATE_TIME",
        "TOTAL_INJURIES": "INJURIES_DIRECT + INJURIES_INDIRECT (skipna=False)",
        "TOTAL_DEATHS": "DEATHS_DIRECT + DEATHS_INDIRECT (skipna=False)",
        "ANY_INJURY": "TOTAL_INJURIES > 0, preserving unknown total",
        "ANY_DEATH": "TOTAL_DEATHS > 0, preserving unknown total",
        "WIND_KT": "MG/MS MAGNITUDE retained for the six wind types; EG/ES amounts deliberately masked pending training-only measured-donor replacement; non-wind structural 0",
        "HAIL_IN": "MAGNITUDE restricted to Hail/Marine Hail; otherwise structural 0",
        "TOR_LENGTH": "Original TOR_LENGTH for Tornado; otherwise structural 0",
        "TOR_WIDTH": "Original TOR_WIDTH for Tornado; otherwise structural 0",
        "MAGNITUDE_TYPE": "Original wind EG=estimated gust, MG=measured gust, ES=estimated sustained, MS=measured sustained; unexpected missing/invalid wind type raises; non-wind NOT_APPLICABLE",
        "ENDPOINT_DISPLACEMENT_KM": "Haversine of two complete valid original endpoints; Earth radius 6371.0088 km",
        "COORDS_MISSING": "1 if any of BEGIN_LAT/BEGIN_LON/END_LAT/END_LON is originally absent, else 0; before statistical imputation",
    }
    unit = {
        "YEAR": "calendar year", "MONTH": "month number 1–12", "WEEKDAY": "Monday=0 … Sunday=6",
        "IS_WEEKEND": "0/1", "START_HOUR": "reported local clock decimal hours [0,24)",
        "END_HOUR": "reported local clock decimal hours [0,24)", "DURATION_H": "hours",
        "TOTAL_INJURIES": "persons", "TOTAL_DEATHS": "persons", "ANY_INJURY": "0/1", "ANY_DEATH": "0/1",
        "WIND_KT": "knots", "HAIL_IN": "inches", "TOR_LENGTH": "miles", "TOR_WIDTH": "yards",
        "BEGIN_LAT": "degrees latitude", "END_LAT": "degrees latitude",
        "BEGIN_LON": "degrees longitude", "END_LON": "degrees longitude",
        "ENDPOINT_DISPLACEMENT_KM": "kilometres",
        "MAGNITUDE": "knots for wind; inches for hail; never jointly modelled",
        "INJURIES_DIRECT": "persons", "INJURIES_INDIRECT": "persons", "DEATHS_DIRECT": "persons", "DEATHS_INDIRECT": "persons",
        "DAMAGE_PROPERTY": "reported monetary text with suffix", "DAMAGE_CROPS": "reported monetary text with suffix",
        "BEGIN_RANGE": "miles from reported reference location", "END_RANGE": "miles from reported reference location",
        "BEGIN_AZIMUTH": "reported compass direction", "END_AZIMUTH": "reported compass direction",
        "EVENT_ID": "identifier, no metric unit", "EPISODE_ID": "identifier, no metric unit",
        "STATE": "state/territory category", "STATE_FIPS": "state code, no metric unit",
        "EVENT_TYPE": "event-type category", "CZ_TYPE": "county/zone/marine-zone category",
        "CZ_FIPS": "county/zone code, no metric unit", "CZ_NAME": "county/zone name",
        "WFO": "weather forecast office code", "CZ_TIMEZONE": "reported timezone category",
        "SOURCE": "reporting-source category", "MAGNITUDE_TYPE": "unordered EG/MG/ES/MS reporting category",
        "GEO_KEY": "unordered contextual geographic code", "MONTH_NAME": "calendar month name",
        "SEASON": "unordered Winter/Spring/Summer/Autumn category",
        "TOR_F_SCALE": "damage-based Enhanced Fujita rating category",
        "FLOOD_CAUSE": "flood-cause category", "CATEGORY": "reported specialized category code",
        "TOR_OTHER_WFO": "continuation weather office code", "TOR_OTHER_CZ_STATE": "continuation state code",
        "TOR_OTHER_CZ_FIPS": "continuation county/zone code", "TOR_OTHER_CZ_NAME": "continuation county/zone name",
        "BEGIN_LOCATION": "reported reference place name", "END_LOCATION": "reported reference place name",
        "EVENT_NARRATIVE": "free text", "EPISODE_NARRATIVE": "free text", "DATA_SOURCE": "archive data-source category",
        "COORDS_MISSING": "0/1",
    }
    for endpoint in ["BEGIN", "END"]:
        unit.update({endpoint + "_YEARMONTH": "calendar YYYYMM", endpoint + "_DAY": "calendar day of month",
                     endpoint + "_TIME": "reported clock HHMM notation", endpoint + "_DATE_TIME": "reported wall-clock datetime " + DATETIME_FORMAT})
    applicability = {
        "WIND_KT": "six explicitly listed wind event types; MG/MS retained, EG/ES deliberately masked for pipeline replacement; structural 0 otherwise",
        "HAIL_IN": "Hail/Marine Hail; structural 0 otherwise",
        "MAGNITUDE_TYPE": "wind reporting method; NOT_APPLICABLE outside the six wind types",
        "TOR_LENGTH": "Tornado; structural 0 outside Tornado in model view only",
        "TOR_WIDTH": "Tornado; structural 0 outside Tornado in model view only",
        "TOR_F_SCALE": "Tornado damage survey rating",
        "FLOOD_CAUSE": "flood-specific reporting field",
        "CATEGORY": "specialized event category where populated",
        "MAGNITUDE": "wind/hail measurement, with event-specific units",
        "ENDPOINT_DISPLACEMENT_KM": "only when both original endpoints are complete and globally valid",
    }
    for name in ["TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS", "TOR_OTHER_CZ_NAME"]:
        applicability[name] = "specialized cross-office/zone Tornado continuation reporting"
    for endpoint in ["BEGIN", "END"]:
        for suffix in ["RANGE", "AZIMUTH", "LOCATION"]:
            applicability[endpoint + "_" + suffix] = "reported reference-location metadata where applicable/available"
        for suffix in ["LAT", "LON"]:
            applicability[endpoint + "_" + suffix] = "geolocated reports where original coordinates are available"
    raw_reasons = {
        "DAMAGE_PROPERTY": ("target source", "Only used to reconstruct separate y; never a feature."),
        "DAMAGE_CROPS": ("excluded related outcome", "Related agricultural loss reporting has a substantial availability gap (Notebook 01: 3.46% missing among known property labels versus 87.09% in the unknown pool). Agricultural exposure/reporting differs from property-damage context; this does not alone establish leakage."),
        "TOR_F_SCALE": ("excluded damage-based rating", "Rating is damage-based and would reveal damage-assessment information."),
        "EVENT_NARRATIVE": ("excluded narrative", "Text can describe property damage and label construction; no narrative features."),
        "EPISODE_NARRATIVE": ("excluded narrative", "Text can describe property damage and label construction; no narrative features."),
        "FLOOD_CAUSE": ("excluded specialized field", "Explicit initial policy excludes this flood-specific explanatory field; no blanket claim of leakage for specialized metadata."),
        "EVENT_ID": ("record key", "Unique mapping key only; excluded from X."),
        "EPISODE_ID": ("grouping key", "Episode dependence is controlled by grouped splitting; excluded from X."),
        "STATE_FIPS": ("excluded duplicate geography representation", "STATE and contextual GEO_KEY supply initial geography; do not treat FIPS as a metric."),
        "CZ_FIPS": ("feature input only", "Replaced in X by STATE × CZ_TYPE × CZ_FIPS; code has no standalone metric interpretation."),
        "CZ_NAME": ("excluded place name", "Initial policy uses the contextual geographic code instead of an additional name representation."),
        "BEGIN_LOCATION": ("excluded place name", "Fine-scale reference place text is outside the initial policy; coordinates provide the selected spatial representation."),
        "END_LOCATION": ("excluded place name", "Fine-scale reference place text is outside the initial policy; coordinates provide the selected spatial representation."),
        "DATA_SOURCE": ("excluded archive field", "Archive ingestion/source marker is outside the selected reporting-context fields."),
        "CATEGORY": ("excluded specialized field", "Outside the declared initial sets; specialized category availability/meaning requires a separate later case."),
        "MONTH_NAME": ("excluded redundant time representation", "Numeric MONTH is derived consistently from the validated beginning datetime."),
        "MAGNITUDE": ("feature input only", "Split into event-specific WIND_KT and HAIL_IN so unlike measurement units are not mixed."),
    }
    for endpoint in ["BEGIN", "END"]:
        for suffix in ["RANGE", "AZIMUTH"]:
            raw_reasons[endpoint + "_" + suffix] = (
                "optional candidate outside initial sets",
                "Reference-location distance/direction are potentially informative specialized metadata. "
                "They require a separate representation and availability check; omitted for a bounded initial configuration, not assumed redundant or leaky.",
            )
        for suffix in ["YEARMONTH", "DAY", "TIME", "DATE_TIME"]:
            raw_reasons[endpoint + "_" + suffix] = (
                "feature input only", "Validated to derive calendar/clock/duration features; raw overlapping time representations do not enter X.")
    for name in ["INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT"]:
        raw_reasons[name] = ("feature input only", "Used for totals/any indicators in B; raw components are not additionally included.")
    for name in ["TOR_OTHER_WFO", "TOR_OTHER_CZ_STATE", "TOR_OTHER_CZ_FIPS", "TOR_OTHER_CZ_NAME"]:
        raw_reasons[name] = ("excluded specialized tornado continuation field", "Cross-office/zone tornado continuation metadata require specialized linkage; outside the initial rowwise policy, not automatically leakage.")

    def dependence(name):
        if name in ["DAMAGE_PROPERTY", "TOR_F_SCALE", "EVENT_NARRATIVE", "EPISODE_NARRATIVE"]:
            return "Direct damage content or damage-based definition; excluded from X."
        if name == "DAMAGE_CROPS":
            return "Related reported outcome with a major availability gap; leakage is not established by association alone."
        if name in ["MAGNITUDE", "WIND_KT", "MAGNITUDE_TYPE"]:
            return ("Wind EG/ES estimates may be informed by damage; their amounts are masked and replaced using training-only MG/MS donors. "
                    "Replacement does not establish independence from reporting or damage. MAGNITUDE_TYPE remains in C; compare with/without it in Phase 3.")
        if name in ["SOURCE", "WFO", "EVENT_TYPE"]:
            return "Reporting/selection processes can depend on impacts. Strong Wind remains included; office differences do not prove incorrect default zeroes."
        if name.startswith(("INJURIES", "DEATHS", "TOTAL_", "ANY_")):
            return "Retrospective human outcomes can depend on event severity and reporting; permitted for this retrospective task."
        if name in SPATIAL_COLUMNS or name == "COORDS_MISSING" or name.startswith("TOR_"):
            return "Spatial/geometry availability and investigation intensity may depend on severity and reporting."
        return "Archive/reporting selection may matter; no causal independence or factual accuracy is assumed."

    def availability(series, mask):
        return int(series.loc[mask].notna().sum()), int(mask.sum())

    lineage = {name: [name] for name in FEATURE_SETS["C"]["categorical"] + FEATURE_SETS["C"]["numeric"] if name in raw.columns}
    lineage.update({
        "GEO_KEY": ["STATE", "CZ_TYPE", "CZ_FIPS"],
        "SEASON": ["BEGIN_DATE_TIME"],
        "MONTH": ["BEGIN_DATE_TIME"], "WEEKDAY": ["BEGIN_DATE_TIME"], "IS_WEEKEND": ["BEGIN_DATE_TIME"],
        "START_HOUR": ["BEGIN_DATE_TIME"], "END_HOUR": ["END_DATE_TIME"],
        "DURATION_H": ["BEGIN_DATE_TIME", "END_DATE_TIME"],
        "TOTAL_INJURIES": ["INJURIES_DIRECT", "INJURIES_INDIRECT"],
        "ANY_INJURY": ["INJURIES_DIRECT", "INJURIES_INDIRECT"],
        "TOTAL_DEATHS": ["DEATHS_DIRECT", "DEATHS_INDIRECT"],
        "ANY_DEATH": ["DEATHS_DIRECT", "DEATHS_INDIRECT"],
        "WIND_KT": ["EVENT_TYPE", "MAGNITUDE", "MAGNITUDE_TYPE"], "HAIL_IN": ["EVENT_TYPE", "MAGNITUDE"],
        "TOR_LENGTH": ["EVENT_TYPE", "TOR_LENGTH"], "TOR_WIDTH": ["EVENT_TYPE", "TOR_WIDTH"],
        "MAGNITUDE_TYPE": ["EVENT_TYPE", "MAGNITUDE_TYPE"],
        "ENDPOINT_DISPLACEMENT_KM": COORDINATE_COLUMNS,
        "COORDS_MISSING": COORDINATE_COLUMNS,
    })

    rows = []
    for entity, frame in [("raw", raw), ("model", features)]:
        for name in frame.columns:
            is_model = entity == "model"
            memberships = {"set_" + key: is_model and name in feature_columns(key) for key in FEATURE_SETS}
            if is_model:
                role = "categorical model feature" if name in FEATURE_SETS["C"]["categorical"] else "numeric model feature"
                if name in feature_columns("A"):
                    reason = "Explicit A archive/reporting-context allowlist; retained in nested B and C."
                elif name in feature_columns("B"):
                    reason = "Explicit B retrospective course/consequence/intensity extension; retained in C."
                else:
                    reason = "Explicit C expanded reporting/geometry extension; block recorded for later targeted comparisons."
            else:
                role, reason = raw_reasons.get(name, (
                    "model source retained separately", "Original field supplies its explicitly permitted model representation; raw values remain unchanged."))
            kn, kd = availability(frame[name], known_mask)
            un, ud = availability(frame[name], ~known_mask)
            rows.append({
                "entity": entity, "column": name, "role": role,
                "origin": origin.get(name, "original NOAA " + name) if is_model else "original NOAA details export: " + name,
                "unit": unit[name],
                "applicability": applicability.get(name, "all event types; genuine missing values remain unknown"),
                "available_known_n": kn, "known_pool_n": kd,
                "available_known_pct": 100 * kn / kd if kd else np.nan,
                "available_application_n": un, "application_pool_n": ud,
                "available_application_pct": 100 * un / ud if ud else np.nan,
                "availability_meaning": "non-missing in this snapshot; model structural zeros/NOT_APPLICABLE are representational values; WIND_KT EG/ES gaps are deliberate masking of present estimates, not original measurement absence",
                **memberships,
                "C_block": next((block for block, names in C_BLOCKS.items() if name in names), "") if is_model else "",
                "possible_damage_or_reporting_dependence": dependence(name),
                "decision_reason": reason,
                "dtype": str(frame[name].dtype),
                "raw_input_columns": " | ".join(lineage[name]) if is_model else name,
                "supplies_model_features": " | ".join(feature for feature, inputs in lineage.items() if name in inputs) if not is_model else name,
            })
    policy = pd.DataFrame(rows)
    validate_policy_features(features, policy)
    return policy
