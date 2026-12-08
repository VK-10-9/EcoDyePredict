"""Export trained EcoDyePredict models, metrics, and dataset summaries for static web deployment."""

import json
import pathlib
import sys

if __package__ is None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import DYE_INFO, FEATURE_LABELS, FEATURES, MODELS_DIR, PROCESSED_DIR, ROOT, TARGET

PUBLIC_DATA_DIR = ROOT / "public" / "data"


def serialize_model(model) -> dict:
    """Serialize a trained regressor into compact JSON for exact client-side inference."""
    cls_name = type(model).__name__
    if cls_name == "XGBRegressor":
        raw = json.loads(model.get_booster().save_raw("json").decode("utf-8"))
        trees = raw["learner"]["gradient_booster"]["model"]["trees"]
        base_score_raw = str(raw["learner"]["learner_model_param"]["base_score"])
        base_score = float(base_score_raw.strip("[]"))
        return {
            "type": "xgboost",
            "base_score": base_score,
            "trees": [
                {
                    "l": t["left_children"],
                    "r": t["right_children"],
                    "i": t["split_indices"],
                    "c": t["split_conditions"],
                    "w": t["base_weights"],
                }
                for t in trees
            ],
        }
    if cls_name == "DecisionTreeRegressor":
        tree = model.tree_
        return {
            "type": "decision_tree",
            "tree": {
                "l": tree.children_left.tolist(),
                "r": tree.children_right.tolist(),
                "i": tree.feature.tolist(),
                "c": tree.threshold.tolist(),
                "v": [float(v[0][0]) for v in tree.value],
            },
        }
    if cls_name == "RandomForestRegressor":
        return {
            "type": "random_forest",
            "trees": [serialize_model(est)["tree"] for est in model.estimators_],
        }
    if cls_name == "Pipeline":
        scaler = model.named_steps["sc"]
        reg = model.named_steps["m"]
        return {
            "type": "linear",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": reg.coef_.tolist(),
            "intercept": float(reg.intercept_),
        }
    raise TypeError(f"Unsupported model class for web export: {cls_name}")


def evaluate_exported_model(exported: dict, X: np.ndarray) -> np.ndarray:
    """Reference Python evaluator mirroring the exact client-side JS inference logic."""
    mtype = exported["type"]
    if mtype == "xgboost":
        base = exported["base_score"]
        trees = exported["trees"]
        preds = []
        for row in X:
            total = base
            for t in trees:
                nid = 0
                left, right, sind, scond, weights = t["l"], t["r"], t["i"], t["c"], t["w"]
                while left[nid] != -1:
                    val = np.float32(row[sind[nid]])
                    thr = np.float32(scond[nid])
                    nid = left[nid] if val < thr else right[nid]
                total += weights[nid]
            preds.append(float(np.clip(total, 0.0, 100.0)))
        return np.array(preds)

    if mtype == "decision_tree":
        t = exported["tree"]
        preds = []
        for row in X:
            nid = 0
            while t["l"][nid] != -1:
                nid = t["l"][nid] if row[t["i"][nid]] <= t["c"][nid] else t["r"][nid]
            preds.append(float(np.clip(t["v"][nid], 0.0, 100.0)))
        return np.array(preds)

    if mtype == "random_forest":
        all_tree_preds = [
            evaluate_exported_model({"type": "decision_tree", "tree": t}, X) for t in exported["trees"]
        ]
        return np.clip(np.mean(all_tree_preds, axis=0), 0.0, 100.0)

    if mtype == "linear":
        scaled = (X - np.array(exported["mean"])) / np.array(exported["scale"])
        raw_preds = scaled @ np.array(exported["coef"]) + exported["intercept"]
        return np.clip(raw_preds, 0.0, 100.0)

    raise ValueError(f"Unknown exported model type: {mtype}")


def export_web_bundle(
    models_dir: pathlib.Path = MODELS_DIR,
    processed_dir: pathlib.Path = PROCESSED_DIR,
    out_file: pathlib.Path = PUBLIC_DATA_DIR / "models_bundle.json",
) -> pathlib.Path:
    """Bundle registry, metrics, dataset summary, and serialized models into a single JSON file."""
    models_dir = pathlib.Path(models_dir)
    processed_dir = pathlib.Path(processed_dir)
    out_file = pathlib.Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    registry = json.loads((models_dir / "dye_registry.json").read_text())
    dyes_payload = {}

    for dye, reg_info in registry.items():
        slug = reg_info["slug"]
        metrics = json.loads((models_dir / slug / "metrics.json").read_text())
        model = joblib.load(models_dir / slug / "best_model.joblib")
        df = pd.read_csv(processed_dir / f"dataset_{slug}.csv")

        stats_df = df[FEATURES + [TARGET]].describe().round(2)
        stats = {
            col: {stat: float(stats_df.loc[stat, col]) for stat in stats_df.index}
            for col in stats_df.columns
        }

        dyes_payload[dye] = {
            "slug": slug,
            "info": DYE_INFO.get(
                dye,
                {
                    "class": "Biomass Adsorption",
                    "optimal_pH": "Standard",
                    "mechanism": "Surface adsorption onto pumpkin seed husk biomacromolecules.",
                    "notes": "Evaluated across standard operating conditions.",
                },
            ),
            "metrics": metrics,
            "stats": stats,
            "rows": df[FEATURES + [TARGET]].round(4).to_dict(orient="records"),
            "model": serialize_model(model),
        }

    bundle = {
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "registry": registry,
        "dyes": dyes_payload,
    }
    out_file.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_file.stat().st_size / 1024.0
    print(f"Exported web bundle -> {out_file} ({size_kb:.1f} KB)")
    return out_file


if __name__ == "__main__":
    export_web_bundle()
