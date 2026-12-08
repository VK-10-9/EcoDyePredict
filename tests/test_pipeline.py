"""Automated unit and integration tests for the EcoDyePredict pipeline."""

import json
import pathlib
import py_compile

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import DATA_FILE, DYE_INFO, FEATURES, MODELS_DIR, PROCESSED_DIR, ROOT, TARGET
from src.export_web import PUBLIC_DATA_DIR, evaluate_exported_model
from src.preprocess import build_processed_dataset, clean_dataset, load_source_data
from src.train import train_and_evaluate


def test_final_dataset_integrity():
    assert DATA_FILE.exists(), f"Missing final dataset at {DATA_FILE}"
    df = load_source_data(DATA_FILE)
    assert len(df) == 1000
    cleaned, log = clean_dataset(df)
    assert len(cleaned) == 1000
    assert log["dropped_missing_values"] == 0
    assert log["dropped_out_of_range"] == 0
    assert log["dropped_duplicates"] == 0
    assert set(cleaned["dye"].unique()) == {"methylene blue", "crystal violet", "congo red"}


def test_clean_dataset_filters_invalid_rows():
    sample = pd.DataFrame(
        [
            {"pH": 7.0, "dosage_g_L": 5.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 75.0, "dye": "Methylene Blue"},
            {"pH": 7.0, "dosage_g_L": 5.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 75.0, "dye": "methylene blue"},  # duplicate
            {"pH": 15.0, "dosage_g_L": 5.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 75.0, "dye": "Methylene Blue"},  # bad pH
            {"pH": 7.0, "dosage_g_L": 0.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 75.0, "dye": "Methylene Blue"},   # bad dosage
            {"pH": 7.0, "dosage_g_L": 5.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 120.0, "dye": "Methylene Blue"},  # bad removal
            {"pH": None, "dosage_g_L": 5.0, "conc_mg_L": 50.0, "time_min": 60, "temp_C": 30, "removal_pct": 50.0, "dye": "Methylene Blue"},  # missing
        ]
    )
    cleaned, log = clean_dataset(sample)
    assert len(cleaned) == 1
    assert log["dropped_missing_values"] == 1
    assert log["dropped_out_of_range"] == 3
    assert log["dropped_duplicates"] == 1


def test_preprocess_and_train_pipeline_smoke(tmp_path):
    out_csv = tmp_path / "mb.csv"
    df_mb, log = build_processed_dataset(input_path=DATA_FILE, out_path=out_csv, dye="methylene blue")
    assert out_csv.exists()
    assert len(df_mb) > 300
    assert log["dye"] == "methylene blue"

    out_models = tmp_path / "models_mb"
    metrics = train_and_evaluate(data_path=out_csv, out_dir=out_models)
    assert (out_models / "best_model.joblib").exists()
    assert (out_models / "metrics.json").exists()
    assert metrics["models"][metrics["best"]]["test_r2"] > 0.85


def test_saved_models_and_registry():
    registry_path = MODELS_DIR / "dye_registry.json"
    assert registry_path.exists(), "models/dye_registry.json must exist"
    registry = json.loads(registry_path.read_text())

    assert set(registry.keys()) == {"methylene blue", "crystal violet", "congo red"}

    for dye, info in registry.items():
        slug = info["slug"]
        model_path = MODELS_DIR / slug / "best_model.joblib"
        metrics_path = MODELS_DIR / slug / "metrics.json"
        processed_path = PROCESSED_DIR / f"dataset_{slug}.csv"

        assert model_path.exists()
        assert metrics_path.exists()
        assert processed_path.exists()
        assert dye in DYE_INFO

        metrics = json.loads(metrics_path.read_text())
        assert metrics["models"][metrics["best"]]["test_r2"] > 0.85

        model = joblib.load(model_path)
        midpoint = {f: (metrics["ranges"][f][0] + metrics["ranges"][f][1]) / 2.0 for f in FEATURES}
        pred = float(model.predict(pd.DataFrame([midpoint], columns=FEATURES))[0])
        assert 0.0 <= pred <= 100.0


def test_app_syntax_compiles():
    app_path = ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)


def test_web_bundle_parity_and_vercel_files():
    assert (ROOT / "vercel.json").exists()
    assert (ROOT / "public" / "index.html").exists()
    assert (ROOT / "public" / "app.js").exists()
    assert (ROOT / "public" / "styles.css").exists()

    bundle_path = PUBLIC_DATA_DIR / "models_bundle.json"
    assert bundle_path.exists(), "Run python src/export_web.py to build models_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    assert set(bundle["dyes"].keys()) == {"methylene blue", "crystal violet", "congo red"}

    for dye, entry in bundle["dyes"].items():
        slug = entry["slug"]
        model = joblib.load(MODELS_DIR / slug / "best_model.joblib")
        df = pd.read_csv(PROCESSED_DIR / f"dataset_{slug}.csv")
        X = df[FEATURES]

        joblib_preds = np.clip(model.predict(X), 0.0, 100.0)
        exported_preds = evaluate_exported_model(entry["model"], X.to_numpy())
        max_diff = float(np.max(np.abs(joblib_preds - exported_preds)))
        assert max_diff < 1e-3, f"Exported web model mismatch for {dye}: max_diff={max_diff}"

