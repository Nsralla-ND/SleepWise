"""Train, evaluate and save the five course pipelines."""
import json
import os
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import GridSearchCV

from .baseline import metrics
from .config import ARTIFACTS, FEATURES, LABELS, REPORTS, SEED
from .data import load_data
from .models.course import candidates
from .preprocessing import make_pipeline
from .protocol import course_split

NAMES = list(candidates())


def artifact_path(name):
    return ARTIFACTS / (name.lower().replace(" ", "_") + ".joblib")


def evaluate(model, X, y):
    predictions = model.predict(X)
    scores = metrics(y, [LABELS[i] for i in predictions])
    probabilities = model.predict_proba(X)
    curves = {}
    for column, code in enumerate(model.classes_):
        label = LABELS[code]
        fpr, tpr, _ = roc_curve(y == label, probabilities[:, column])
        curves[label] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), auc=float(auc(fpr, tpr)))
    scores["roc"] = curves
    scores["auc"] = float(np.mean([curve["auc"] for curve in curves.values()]))
    return scores


def fit_model(name, data):
    estimator, grid = candidates()[name]
    X, y, groups, _, audit = data
    train_rows, test_rows, cv = course_split(X, y)
    features = X.iloc[train_rows]
    # XGBoost requires contiguous integer labels. Use one mapping for all models.
    target = y.iloc[train_rows].map(LABELS.index)
    search = GridSearchCV(
        make_pipeline(estimator), {"model__" + k: v for k, v in grid.items()},
        scoring=["accuracy", "f1_macro"], refit="f1_macro", cv=cv, error_score="raise"
    )
    search.fit(features, target)
    model = search.best_estimator_
    results = {
        "name": name,
        "sha256": audit["sha256"],
        "train": len(train_rows), "test": len(test_rows),
        "shared_profiles": len(set(groups.iloc[train_rows]) & set(groups.iloc[test_rows])),
        "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        "cv": {k: float(search.cv_results_[k][search.best_index_])
               for k in ("mean_test_accuracy", "std_test_accuracy",
                         "mean_test_f1_macro", "std_test_f1_macro")},
    }
    # Use training rows for this descriptive measure, leaving the test set for scoring.
    changes = permutation_importance(model, features, target, scoring="f1_macro",
                                     n_repeats=5, random_state=SEED)
    results["importance"] = dict(zip(FEATURES, changes.importances_mean.tolist()))
    results["scores"] = evaluate(model, X.iloc[test_rows], y.iloc[test_rows])
    return {"model": model, "results": results}


def train(name):
    bundle = fit_model(name, load_data())
    ARTIFACTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACTS) as folder:
        tmp = os.path.join(folder, "model.joblib")
        joblib.dump(bundle, tmp)
        os.replace(tmp, artifact_path(name))
    return bundle["results"]


def load_saved(name, digest):
    path = artifact_path(name)
    if not path.exists():
        return None
    saved = joblib.load(path)
    if saved["results"]["sha256"] != digest:
        return None
    return saved


def compare(rows):
    return sorted(rows, key=lambda row: (-row["cv"]["mean_test_f1_macro"], row["name"]))


if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    rows = compare([train(name) for name in NAMES])
    (REPORTS / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(row["name"], row["cv"], row["scores"]["macro_f1"], row["shared_profiles"])
