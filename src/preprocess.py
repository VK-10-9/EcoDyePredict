"""
Step 1 - Load, normalize, validate, and split the EcoDyePredict dataset per dye.

Usage:
  python src/preprocess.py                      # auto-picks largest dye
  python src/preprocess.py --dye "methylene blue"
"""
import argparse
import json
import pathlib
import sys

if __package__ is None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd
from src.config import (
    COLUMN_ALIASES,
    DATA_FILE,
    EXPORT_COLUMNS,
    FEATURES,
    PROCESSED_DIR,
    TARGET,
)


def load_source_data(input_path: pathlib.Path) -> pd.DataFrame:
    """Load the source CSV (or all CSVs if a directory is passed) and normalize columns."""
    path = pathlib.Path(input_path)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {path}")
        parts = []
        for f in files:
            part = pd.read_csv(f)
            part["source_dataset"] = f.name
            parts.append(part)
        df = pd.concat(parts, ignore_index=True)
    else:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        df["source_dataset"] = path.name

    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Coerce types, validate physical bounds, and deduplicate experimental rows."""
    cleaned = df.copy()
    if "adsorbent" not in cleaned.columns:
        cleaned["adsorbent"] = "pumpkin seed husk"
    if "source_dataset" not in cleaned.columns:
        cleaned["source_dataset"] = DATA_FILE.name

    for col in FEATURES + [TARGET]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in ["dye", "adsorbent"]:
        cleaned[col] = cleaned[col].astype("string").str.strip().str.lower()

    log = {"rows_read": int(len(cleaned))}

    missing_mask = cleaned[FEATURES + [TARGET, "dye"]].isna().any(axis=1)
    log["dropped_missing_values"] = int(missing_mask.sum())
    cleaned = cleaned[~missing_mask]

    out_of_range = (
        ~cleaned[TARGET].between(0, 100)
        | ~cleaned["pH"].between(0, 14)
        | (cleaned[["dosage_g_L", "conc_mg_L", "time_min"]] <= 0).any(axis=1)
    )
    log["dropped_out_of_range"] = int(out_of_range.sum())
    cleaned = cleaned[~out_of_range]

    dup_mask = cleaned.duplicated(subset=FEATURES + [TARGET, "dye"])
    log["dropped_duplicates"] = int(dup_mask.sum())
    cleaned = cleaned[~dup_mask]

    return cleaned.reset_index(drop=True), log


def build_processed_dataset(
    input_path: pathlib.Path = DATA_FILE,
    out_path: pathlib.Path = PROCESSED_DIR / "dataset.csv",
    dye: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Validate source data, optionally filter by dye, and write processed CSV + summary."""
    raw_df = load_source_data(input_path)
    cleaned_df, log = clean_dataset(raw_df)

    if cleaned_df.empty:
        raise ValueError(f"No valid rows left after cleaning.\n{json.dumps(log, indent=2)}")

    counts = cleaned_df["dye"].value_counts()
    if dye is not None:
        target_dye = dye.strip().lower()
        if target_dye not in counts.index:
            raise ValueError(f"Dye '{target_dye}' not found. Available: {list(counts.index)}")
        final_df = cleaned_df[cleaned_df["dye"] == target_dye].copy()
        log["dye"] = target_dye
    else:
        target_dye = str(counts.index[0])
        final_df = cleaned_df[cleaned_df["dye"] == target_dye].copy()
        log["dye"] = target_dye

    log["rows_final"] = int(len(final_df))
    log["adsorbents"] = sorted(final_df["adsorbent"].dropna().unique().tolist())
    log["constant_features"] = [c for c in FEATURES if final_df[c].nunique() <= 1]

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_df[EXPORT_COLUMNS].to_csv(out, index=False)
    (out.parent / f"{out.stem}_summary.json").write_text(json.dumps(log, indent=2))
    return final_df[EXPORT_COLUMNS], log


def main():
    ap = argparse.ArgumentParser(description="Validate and preprocess EcoDyePredict dataset.")
    ap.add_argument("--input", default=str(DATA_FILE), help="Path to source CSV dataset")
    ap.add_argument("--out", default=str(PROCESSED_DIR / "dataset.csv"), help="Output processed CSV path")
    ap.add_argument("--dye", default=None, help="Dye name to lock (case-insensitive)")
    args = ap.parse_args()

    try:
        df, log = build_processed_dataset(
            input_path=pathlib.Path(args.input),
            out_path=pathlib.Path(args.out),
            dye=args.dye,
        )
    except Exception as exc:
        sys.exit(str(exc))

    print(f"Locked dye: {log['dye']} | final rows: {len(df)}")
    print(json.dumps({k: v for k, v in log.items() if k.startswith("dropped")}, indent=2))
    if log["constant_features"]:
        print(f"WARNING: constant features: {log['constant_features']}")
    if len(df) < 40:
        print("WARNING: under 40 rows: scores may be unstable.")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
