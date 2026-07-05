"""Train and evaluate flood-risk classifiers on Kerala rainfall data.

Run:
    python train_model.py

Outputs:
    models/flood_model.joblib  - the best model, refitted on the full dataset
    models/metrics.json        - cross-validated scores, feature importances,
                                 and historical medians used by the app

Why cross-validation?
    The dataset has only 118 rows (one per year, 1901-2018). A single
    train/test split on data this small gives unstable numbers, so we use
    5-fold stratified cross-validation and report mean +/- std for every
    metric. That is the honest way to evaluate on a small dataset.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import MONTHS, load_kerala_data

RANDOM_STATE = 42
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_models() -> dict:
    """Two deliberately different model families.

    - Logistic Regression: simple, linear, easy to explain. Needs scaling,
      so it lives inside a Pipeline with StandardScaler.
    - Random Forest: non-linear, captures interactions between months,
      no scaling needed.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE
        ),
    }


def main() -> None:
    df = load_kerala_data()
    X = df[MONTHS].to_numpy()
    y = df["FLOODS"].to_numpy()

    print(
        f"Dataset: {len(df)} years ({df['YEAR'].min()}-{df['YEAR'].max()}) | "
        f"{int(y.sum())} flood years, {int((1 - y).sum())} normal years\n"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, model in build_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING)
        results[name] = {
            m: {
                "mean": float(np.mean(scores[f"test_{m}"])),
                "std": float(np.std(scores[f"test_{m}"])),
            }
            for m in SCORING
        }
        print(name)
        for m in SCORING:
            r = results[name][m]
            print(f"   {m:<10} {r['mean']:.3f} +/- {r['std']:.3f}")
        print()

    # Pick the winner by cross-validated F1, then refit it on ALL rows so the
    # saved model has seen every year of history before it is used in the app.
    best_name = max(results, key=lambda n: results[n]["f1"]["mean"])
    best_model = build_models()[best_name].fit(X, y)
    print(f"Best model by CV F1: {best_name} -> refitted on the full dataset")

    # Which months matter most? (normalised to sum to 1)
    if best_name == "Random Forest":
        raw_importance = best_model.feature_importances_
    else:
        raw_importance = np.abs(best_model.named_steps["clf"].coef_[0])
    importance = dict(
        zip(MONTHS, (raw_importance / raw_importance.sum()).round(4).tolist())
    )

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, "models/flood_model.joblib")

    payload = {
        "best_model": best_name,
        "n_samples": int(len(df)),
        "year_range": [int(df["YEAR"].min()), int(df["YEAR"].max())],
        "cv_folds": 5,
        "results": results,
        "feature_importance": importance,
        # Historical medians: the app uses these as neutral defaults for the
        # months the user does not control in the what-if predictor.
        "monthly_median_mm": {m: float(df[m].median()) for m in MONTHS},
    }
    with open("models/metrics.json", "w") as f:
        json.dump(payload, f, indent=2)

    print("Saved: models/flood_model.joblib, models/metrics.json")


if __name__ == "__main__":
    main()
