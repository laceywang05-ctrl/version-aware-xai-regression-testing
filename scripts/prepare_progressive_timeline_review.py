"""Build two reproducible, same-architecture model timelines for local review.

Each Vn is a warm-start snapshot of the same gradient-boosting estimator.
Only the number of boosting stages changes; both the training and held-out
evaluation rows stay fixed. These are staged demo versions, not dated runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1] / "artifacts"
STAGES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _write_bundle(
    output: Path, *, task: str, train_x: pd.DataFrame, test_x: pd.DataFrame,
    train_y: pd.Series, test_y: pd.Series, model: object, dataset_note: str,
    class_names: dict[str, str] | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    samples = test_x.copy()
    samples.insert(0, "sample_id", [f"sample-{index:03d}" for index in range(len(samples))])
    samples["target"] = test_y.to_numpy()
    samples.to_csv(output / "samples.csv", index=False)
    manifest = {
        "task": task,
        "label_column": "target",
        "id_column": "sample_id",
        "feature_columns": list(test_x.columns),
        "dataset_note": dataset_note,
        "trusted_model_files": True,
        "explanation_method": "auto",
    }
    if class_names is not None:
        manifest["class_names"] = class_names
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results = []
    for version, stages in enumerate(STAGES, start=1):
        model.set_params(n_estimators=stages)
        model.fit(train_x, train_y)
        filename = f"model_v{version:02d}_trees{stages:03d}.joblib"
        joblib.dump(model, output / filename)
        predicted = model.predict(test_x)
        metric = (accuracy_score(test_y, predicted) if task == "classification"
                  else mean_absolute_error(test_y, predicted))
        results.append({"version": version, "filename": filename, "boosting_stages": stages,
                        "heldout_accuracy" if task == "classification" else "heldout_mae": round(float(metric), 6)})

    notes = {
        "purpose": "Synthetic ordered development timeline for reviewing the project UI; not historical model releases.",
        "architecture": type(model).__name__,
        "fixed_parameters": {"max_depth": 2, "learning_rate": 0.05, "random_state": 42},
        "changed_parameter": "n_estimators, increased with warm_start=True so each version extends the previous fitted ensemble",
        "training_rows": len(train_x), "heldout_rows": len(test_x),
        "evaluation": "Every model is evaluated on the same untouched held-out rows in samples.csv.",
        "version_order": results,
        "review_flow": "Create a project with V1 through V5; append V6 through V9 in one ordered upload, then click Compare saved versions.",
    }
    (output / "TIMELINE_GUIDE.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {len(results)} ordered versions, {len(test_x)} held-out rows")
    for result in results:
        metric_name = "heldout_accuracy" if task == "classification" else "heldout_mae"
        print(f"  V{result['version']}: {result['filename']} | {metric_name}={result[metric_name]:.6f}")


def main() -> None:
    cancer = load_breast_cancer(as_frame=True)
    train_x, test_x, train_y, test_y = train_test_split(
        cancer.data, cancer.target, test_size=0.30, stratify=cancer.target,
        random_state=42,
    )
    _write_bundle(
        ROOT / "progressive_breast_cancer", task="classification",
        train_x=train_x, test_x=test_x, train_y=train_y, test_y=test_y,
        model=GradientBoostingClassifier(max_depth=2, learning_rate=0.05,
                                         random_state=42, warm_start=True),
        dataset_note="Breast Cancer Wisconsin: 569 rows, 30 numeric features, two classes; fixed stratified 398/171 train/test split (seed 42).",
        class_names={"0": "malignant", "1": "benign"},
    )

    values, labels = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=42)
    features = pd.DataFrame(values, columns=[f"x{index}" for index in range(1, 11)])
    target = pd.Series(labels)
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.30, random_state=42,
    )
    _write_bundle(
        ROOT / "progressive_friedman", task="regression",
        train_x=train_x, test_x=test_x, train_y=train_y, test_y=test_y,
        model=GradientBoostingRegressor(max_depth=2, learning_rate=0.05,
                                        random_state=42, warm_start=True),
        dataset_note="Synthetic Friedman #1: 1,000 rows, 10 numeric features, noise 1.0; fixed 700/300 train/test split (seed 42).",
    )


if __name__ == "__main__":
    main()
