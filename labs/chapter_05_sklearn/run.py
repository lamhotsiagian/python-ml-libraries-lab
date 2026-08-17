"""Chapter 5 lab runner: python -m labs.chapter_05_sklearn.run"""

from __future__ import annotations

import joblib
import pandas as pd

from labs.chapter_05_sklearn.pipeline import run


def main() -> None:
    penguins = pd.read_csv("data/penguins.csv")
    model, evaluation = run(penguins)

    print("cv  roc auc :", round(evaluation.cv_auc, 4))
    print("test roc auc:", round(evaluation.test_auc, 4))
    print()
    print(evaluation.report)

    # Persist the WHOLE pipeline: the preprocessing state is part of the model.
    joblib.dump(model, "model.joblib")
    print("saved model.joblib")


if __name__ == "__main__":
    main()
