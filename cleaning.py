from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "csv"
INPUT_FILES = sorted(DATA_DIR.glob("StormEvents_details-ftp_v1.0_d*.csv.gz"))
OUTPUT_FILE = DATA_DIR / "StormEvents_2020_2024_cleaned.csv.gz"
DAMAGE_MULTIPLIERS = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def damage_to_usd(values: pd.Series, column: str) -> pd.Series:
    text = values.astype("string").str.strip()
    parts = text.str.upper().str.extract(r"^(\d+(?:\.\d+)?)([KMB]?)$")
    invalid = text.notna() & parts[0].isna()
    if invalid.any():
        examples = text[invalid].drop_duplicates().head(5).tolist()
        raise ValueError(f"Unexpected values in {column}: {examples}")

    amount = pd.to_numeric(parts[0], errors="raise")
    multiplier = parts[1].map(DAMAGE_MULTIPLIERS)
    return (amount * multiplier).astype("Float64")


def main() -> None:
    if not INPUT_FILES:
        raise FileNotFoundError(f"No yearly StormEvents CSV files found in {DATA_DIR}")

    frames = [pd.read_csv(path, compression="gzip") for path in INPUT_FILES]
    columns = list(frames[0].columns)
    for path, frame in zip(INPUT_FILES[1:], frames[1:]):
        if list(frame.columns) != columns:
            raise ValueError(f"Column mismatch in {path.name}")

    df = pd.concat(frames, ignore_index=True)

    for column in df.select_dtypes(include=["object", "string"]).columns:
        cleaned = df[column].astype("string").str.strip()
        df[column] = cleaned.mask(cleaned.eq(""), pd.NA)

    for column in ("DAMAGE_PROPERTY", "DAMAGE_CROPS"):
        df[f"{column}_USD"] = damage_to_usd(df[column], column)

    df.to_csv(OUTPUT_FILE, index=False, compression="gzip")

    print(f"Read {len(INPUT_FILES)} files: {len(df):,} rows, {len(df.columns)} columns")
    print(f"Exact duplicate rows (preserved): {df.duplicated().sum():,}")
    print(f"Cleaned dataset saved to: {OUTPUT_FILE}")
    print("Added numeric columns: DAMAGE_PROPERTY_USD, DAMAGE_CROPS_USD")


if __name__ == "__main__":
    main()
