"""
Preprocess and train models for every dye in the final EcoDyePredict dataset.

Generates:
  - data/processed/dataset.csv (all cleaned rows)
  - data/processed/dataset_<dye_slug>.csv + summary JSON
  - models/<dye_slug>/best_model.joblib + metrics.json
  - models/dye_registry.json
  - models/best_model.joblib + models/metrics.json (default active dye)
"""
import argparse
import json
import pathlib
import shutil
import sys

if __package__ is None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.config import DATA_FILE, EXPORT_COLUMNS, MODELS_DIR, PRIMARY_DYE, PROCESSED_DIR
from src.export_web import export_web_bundle
from src.preprocess import build_processed_dataset, clean_dataset, load_source_data
from src.train import train_and_evaluate


def train_all(
    input_path: pathlib.Path = DATA_FILE,
    processed_dir: pathlib.Path = PROCESSED_DIR,
    models_dir: pathlib.Path = MODELS_DIR,
) -> dict:
    """Run full preprocessing and model training for all dyes found in input_path."""
    processed_dir = pathlib.Path(processed_dir)
    models_dir = pathlib.Path(models_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_source_data(input_path)
    cleaned_df, full_log = clean_dataset(raw_df)
    cleaned_df[EXPORT_COLUMNS].to_csv(processed_dir / "dataset.csv", index=False)
    (processed_dir / "dataset_summary.json").write_text(json.dumps(full_log, indent=2))

    dyes = cleaned_df["dye"].value_counts().index.tolist()
    print(f"Discovered {len(dyes)} dyes in {input_path.name}: {dyes}")

    registry = {}
    for dye in dyes:
        slug = dye.replace(" ", "_")
        dye_proc = processed_dir / f"dataset_{slug}.csv"
        dye_models = models_dir / slug

        print(f"\n==========================================")
        print(f"Processing & Training: {dye.upper()}")
        print(f"==========================================")

        df_dye, _ = build_processed_dataset(input_path=input_path, out_path=dye_proc, dye=dye)
        metrics = train_and_evaluate(data_path=dye_proc, out_dir=dye_models)
        best_name = metrics["best"]

        registry[dye] = {
            "slug": slug,
            "rows": int(len(df_dye)),
            "best_model": best_name,
            "cv_r2": float(metrics["models"][best_name]["cv_r2"]),
            "test_r2": float(metrics["models"][best_name]["test_r2"]),
            "test_rmse": float(metrics["models"][best_name]["test_rmse"]),
            "test_mae": float(metrics["models"][best_name]["test_mae"]),
            "models_dir": f"models/{slug}",
        }

    # Order registry with primary dye first if present
    if PRIMARY_DYE in registry:
        ordered = {PRIMARY_DYE: registry[PRIMARY_DYE]}
        for k, v in registry.items():
            if k != PRIMARY_DYE:
                ordered[k] = v
        registry = ordered

    (models_dir / "dye_registry.json").write_text(json.dumps(registry, indent=2))

    primary = PRIMARY_DYE if PRIMARY_DYE in registry else (next(iter(registry), None))
    if primary:
        prim_slug = registry[primary]["slug"]
        shutil.copy(models_dir / prim_slug / "best_model.joblib", models_dir / "best_model.joblib")
        shutil.copy(models_dir / prim_slug / "metrics.json", models_dir / "metrics.json")
        print(f"\nDefault active dye set to: {primary} ({prim_slug})")

    print("\nDYE REGISTRY COMPLETE:")
    print(json.dumps(registry, indent=2))
    export_web_bundle(models_dir=models_dir, processed_dir=processed_dir)
    return registry


def main():
    ap = argparse.ArgumentParser(description="Preprocess and train models for all dyes.")
    ap.add_argument("--input", default=str(DATA_FILE), help="Path to source CSV dataset")
    args = ap.parse_args()
    train_all(input_path=pathlib.Path(args.input))


if __name__ == "__main__":
    main()
