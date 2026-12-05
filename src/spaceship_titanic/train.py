"""Compare all models with 5-fold CV, then fit the ensemble and write a Kaggle submission.

Usage (from the project root)::

    python -m src.spaceship_titanic.train
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .models import AveragingEnsemble, accuracy, evaluate, get_models
from .preprocessing import PROJECT_ROOT, make_dataset

REPORTS_DIR = PROJECT_ROOT / "reports"
SUBMISSION_PATH = PROJECT_ROOT / "submissions" / "submission.csv"
ENSEMBLE_SIZE = 3


def main() -> None:
    X, y, groups, X_test, test_ids = make_dataset()
    print(f"Train: {X.shape[0]} rows, {X.shape[1]} features. Test: {X_test.shape[0]} rows.")

    models = get_models()
    results, oof = evaluate(models, X, y, groups)

    # Average the best few models; score the blend on the same out-of-fold predictions.
    top = results["model"].head(ENSEMBLE_SIZE).tolist()
    blend_name = "Ensemble (" + " + ".join(top) + ")"
    table = pd.concat(
        [results, pd.DataFrame([{"model": blend_name, "cv_accuracy": accuracy(y, oof[top].mean(axis=1)), "cv_std": np.nan}])]
    ).sort_values("cv_accuracy", ascending=False).reset_index(drop=True)

    REPORTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    print(table.round(4).to_string(index=False))

    final = AveragingEnsemble({name: models[name] for name in top}).fit(X, y)
    SUBMISSION_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame({"PassengerId": test_ids, "Transported": final.predict(X_test).astype(bool)}).to_csv(
        SUBMISSION_PATH, index=False
    )
    print(f"Saved {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
