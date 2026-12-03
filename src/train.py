"""
Step 2 - Train Linear Regression, Decision Tree, Random Forest, and XGBoost models.

Uses an 80/20 train/test split with 5-fold cross-validation restricted strictly to
the training split. Evaluates R2, RMSE, and MAE on the held-out test set and exports
best_model.joblib + metrics.json.
"""
import argparse
import json
import pathlib
import sys
import warnings

if __package__ is None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import FEATURES, MODELS_DIR, PROCESSED_DIR, SEED, TARGET

warnings.filterwarnings("ignore")


def get_candidate_models(seed: int = SEED) -> dict:
    """Return candidate regression estimators and their CV hyperparameter grids."""
    candidates = {
        "Linear Regression": (
            Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
            {"m__fit_intercept": [True]},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=seed),
            {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [1, 2, 4, 8]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=seed),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [5, 8, 12, None],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
    }
    try:
        from xgboost import XGBRegressor

        candidates["XGBoost"] = (
            XGBRegressor(random_state=seed, verbosity=0),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 4, 5],
                "learning_rate": [0.05, 0.1],
            },
        )
    except ImportError:
        print("xgboost not installed - skipping optional XGBoost model.")
    return candidates


def train_and_evaluate(
    data_path: pathlib.Path,
    out_dir: pathlib.Path,
    seed: int = SEED,
) -> dict:
    """Train all candidate regressors for a processed dataset and save best artifacts."""
    df = pd.read_csv(data_path)
    n = len(df)
    if n < 10:
        raise ValueError(f"Only {n} rows in {data_path} - too few to train reliably.")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    cv = KFold(n_splits=min(5, max(2, len(X_train))), shuffle=True, random_state=seed)

    results, fitted = {}, {}
    for name, (estimator, grid) in get_candidate_models(seed).items():
        gs = GridSearchCV(estimator, grid, cv=cv, scoring="r2", n_jobs=-1).fit(X_train, y_train)
        preds = gs.best_estimator_.predict(X_test)
        results[name] = {
            "cv_r2": float(gs.best_score_),
            "test_r2": float(r2_score(y_test, preds)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "test_mae": float(mean_absolute_error(y_test, preds)),
            "best_params": {
                k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                for k, v in gs.best_params_.items()
            },
        }
        fitted[name] = gs.best_estimator_
        r = results[name]
        print(
            f"  {name:18s} cvR2={r['cv_r2']:.3f}  testR2={r['test_r2']:.3f}  "
            f"RMSE={r['test_rmse']:.2f}  MAE={r['test_mae']:.2f}"
        )

    best_name = max(results, key=lambda k: results[k]["cv_r2"])
    best_model = fitted[best_name]
    test_pred = best_model.predict(X_test)

    Xi, yi = (X_test, y_test) if len(X_test) >= 5 else (X, y)
    imp = permutation_importance(best_model, Xi, yi, n_repeats=30, random_state=seed, scoring="r2")
    importance = {f: float(v) for f, v in zip(FEATURES, imp.importances_mean)}

    warnings_list = []
    if results[best_name]["test_r2"] > 0.98:
        warnings_list.append("Test R2 > 0.98: verify dataset for potential leakage or duplicates.")
    if n < 40:
        warnings_list.append(f"Only {n} rows: model scores may be unstable.")

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out / "best_model.joblib")

    metrics = {
        "dye": str(df["dye"].iloc[0]) if "dye" in df else None,
        "n_rows": int(n),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": FEATURES,
        "ranges": {f: [float(X[f].min()), float(X[f].max())] for f in FEATURES},
        "models": results,
        "best": best_name,
        "importance": importance,
        "test_predictions": {
            "actual": [float(v) for v in y_test.tolist()],
            "predicted": [float(v) for v in test_pred],
        },
        "warnings": warnings_list,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  Best model: {best_name} -> {out / 'best_model.joblib'}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train regression models on a processed EcoDyePredict CSV.")
    ap.add_argument("--data", default=str(PROCESSED_DIR / "dataset.csv"), help="Processed CSV path")
    ap.add_argument("--out", default=str(MODELS_DIR), help="Output directory for model and metrics")
    args = ap.parse_args()

    try:
        train_and_evaluate(pathlib.Path(args.data), pathlib.Path(args.out))
    except Exception as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
