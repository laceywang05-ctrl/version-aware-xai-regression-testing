"""Import the bundled, trusted model timelines into a local dashboard store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xai_regression.projects import ProjectStore


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "projects"
BUNDLES = (
    ("image_classification/official_mnist_cnn_9", "MNIST CNN evolution", "classification"),
    ("tabular_classification/breast_cancer_boosting_9", "Breast cancer tree evolution", "classification"),
    ("regression/friedman_boosting_9", "Friedman regression tree evolution", "regression"),
)


def import_examples(projects_dir: Path, names: set[str] | None = None) -> list[dict]:
    store = ProjectStore(projects_dir)
    existing = {project["name"]: project for project in store.list_projects()}
    results = []
    for relative, name, task in BUNDLES:
        if names is not None and name not in names:
            continue
        if name in existing:
            results.append({"name": name, "status": "already present", "versions": len(existing[name]["versions"])})
            continue
        bundle = EXAMPLES / relative
        guide = json.loads((bundle / "TIMELINE_GUIDE.json").read_text(encoding="utf-8"))
        entries = guide["version_order"]
        if [entry["version"] for entry in entries] != list(range(1, len(entries) + 1)):
            raise ValueError(f"Invalid version order in {bundle}")
        models = [(entry["filename"], (bundle / entry["filename"]).read_bytes()) for entry in entries]
        images = ("images.zip", (bundle / "images.zip").read_bytes()) if (bundle / "images.zip").exists() else None
        project = store.create_project(
            name=name,
            task=task,
            dataset=("samples.csv", (bundle / "samples.csv").read_bytes()),
            manifest=(bundle / "manifest.json").read_bytes(),
            model=models[0],
            history_models=models[1:],
            images=images,
        )
        for entry in entries:
            parent = entry.get("parent_version")
            if parent is not None:
                note = f"From V{parent}: {entry['change']}"
            elif "change" in entry:
                note = entry["change"]
            else:
                note = f"{entry['boosting_stages']} boosting stages; " + (
                    "baseline" if entry["version"] == 1 else f"extends V{entry['version'] - 1}"
                )
            store.set_version_note(project["id"], entry["version"], note)
        results.append({"name": name, "status": "imported", "versions": len(entries)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-dir", type=Path, default=ROOT / "artifacts" / "projects")
    parser.add_argument("--name", action="append", choices=[entry[1] for entry in BUNDLES])
    args = parser.parse_args()
    print(json.dumps(import_examples(args.projects_dir, set(args.name) if args.name else None), indent=2))


if __name__ == "__main__":
    main()
