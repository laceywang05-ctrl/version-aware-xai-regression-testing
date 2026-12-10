"""Build a same-family, six-version Wine classification timeline for LIME demos."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "progressive_wine_logistic"
STRENGTHS = (0.001, 0.003, 0.01, 0.1, 0.3, 1.0)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wine = load_wine(as_frame=True)
    train_x, test_x, train_y, test_y = train_test_split(
        wine.data, wine.target, test_size=0.30, stratify=wine.target, random_state=42
    )
    samples = test_x.copy()
    samples.insert(0, "sample_id", [f"wine-{index:03d}" for index in test_x.index])
    samples["target"] = test_y.to_numpy()
    samples.to_csv(OUTPUT / "samples.csv", index=False)
    manifest = {
        "task": "classification",
        "label_column": "target",
        "id_column": "sample_id",
        "feature_columns": list(wine.feature_names),
        "class_names": {str(index): name for index, name in enumerate(wine.target_names)},
        "dataset_note": "Wine: fixed stratified 124/54 train/test split, random_state=42.",
        "trusted_model_files": True,
        "explanation_method": "lime",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=STRENGTHS[0], max_iter=3000, warm_start=True),
    )
    versions = []
    for number, strength in enumerate(STRENGTHS, start=1):
        model.set_params(logisticregression__C=strength)
        model.fit(train_x, train_y)
        prediction = model.predict(test_x)
        filename = f"model_v{number:02d}_logreg_C{str(strength).replace('.', 'p')}"
        if number > 1:
            filename += f"_from_v{number - 1:02d}"
        filename += ".joblib"
        joblib.dump(model, OUTPUT / filename)
        versions.append({
            "version": number,
            "filename": filename,
            "parent_version": number - 1 if number > 1 else None,
            "C": strength,
            "heldout_accuracy": round(float(accuracy_score(test_y, prediction)), 6),
            "heldout_macro_f1": round(float(f1_score(test_y, prediction, average="macro")), 6),
        })

    guide = {
        "purpose": "Reproducible multi-class, non-tree LIME timeline; illustrative development sequence, not historical releases.",
        "architecture": "StandardScaler + multinomial LogisticRegression at every version",
        "changed_parameter": "C increases; each fit warm-starts from the preceding version's coefficients.",
        "training_rows": len(train_x),
        "heldout_rows": len(test_x),
        "evaluation": "All versions use the same untouched stratified test rows in samples.csv.",
        "explanation": "LIME is selected; Tree SHAP is not applicable to this logistic-regression pipeline.",
        "version_order": versions,
    }
    (OUTPUT / "TIMELINE_GUIDE.json").write_text(json.dumps(guide, indent=2) + "\n", encoding="utf-8")
    print(f"{OUTPUT}: {len(versions)} versions, {len(test_x)} fixed test rows")
    for version in versions:
        print(f"  V{version['version']}: C={version['C']} accuracy={version['heldout_accuracy']:.1%}")


if __name__ == "__main__":
    main()
