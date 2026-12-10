"""Package nine saved CIFAR-10 CNN checkpoints as a local comparison project.

The nine models come from three independent runs of the same CNN architecture:
seeds 42, 43, and 44, each at epoch 5, its validation-selected best epoch,
and epoch 80. This is a checkpoint study, not a progressive design lineage.
No model is retrained by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import joblib
import torch

from xai_regression.cifar10_cnn_training import build_cnn
from xai_regression.neural_explanations import TorchImageClassifier
from xai_regression.projects import ProjectStore


RUNS = (
    (42, "cifar10_cnn_full_2026-10-29"),
    (43, "cifar10_cnn_full_seed43"),
    (44, "cifar10_cnn_full_seed44"),
)
PROJECT_NAME = "CIFAR-10 CNN checkpoint study (9 models)"


def build_study(root: Path, output: Path, *, create_project: bool) -> dict:
    source = root / "artifacts"
    output.mkdir(parents=True, exist_ok=True)
    primary = source / RUNS[1][1] / "upload_bundle"
    canonical_data = (primary / "samples.csv").read_bytes()
    for _, name in RUNS:
        other = source / name / "upload_bundle" / "samples.csv"
        if other.read_bytes() != canonical_data:
            raise ValueError(f"Dataset rows differ for {name}; the checkpoints cannot share one project.")
    copyfile(primary / "samples.csv", output / "samples.csv")
    copyfile(primary / "images.zip", output / "images.zip")
    manifest = json.loads((primary / "manifest.json").read_text(encoding="utf-8"))
    manifest["dataset_note"] = (
        "CIFAR-10 checkpoint study on the same 1,000 official test images. "
        "Three independent seeds use the same CNN architecture; each contributes "
        "epoch 5, a validation-selected best checkpoint, and epoch 80. "
        "Saved order groups run and checkpoint stage, not incremental releases. "
        "Grad-CAM is exploratory."
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    versions = []
    fingerprints = set()
    for seed, folder in RUNS:
        run = source / folder
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if config["seed"] != seed or tuple(config.get("widths") or (32, 64, 128)) != (32, 64, 128):
            raise ValueError(f"Unexpected training configuration for {folder}.")
        for stage, checkpoint in (("early", "baseline.pt"), ("best", "best.pt"), ("last", "last.pt")):
            saved = torch.load(run / checkpoint, map_location="cpu", weights_only=False)
            epoch = int(saved["epoch"])
            network = build_cnn(config["mean"], config["std"])
            network.load_state_dict(saved["model"])
            network.eval()
            filename = f"cnn_seed{seed}_{stage}_epoch{epoch:02d}.joblib"
            joblib.dump(TorchImageClassifier(network, (32, 32, 3), list(range(10))), output / filename)
            digest = hashlib.sha256((output / filename).read_bytes()).hexdigest()
            if digest in fingerprints:
                raise ValueError(f"Duplicate checkpoint: {filename}.")
            fingerprints.add(digest)
            versions.append({"filename": filename, "seed": seed, "stage": stage, "epoch": epoch,
                             "source_checkpoint": str(run / checkpoint), "sha256": digest})
    guide = {"project_name": PROJECT_NAME, "dataset": "1,000 fixed CIFAR-10 test images",
             "architecture": "same six-convolution CNN with widths 32/64/128",
             "interpretation": "Three independent training runs; order groups seed and checkpoint stage, not progressive releases.",
             "versions": versions}
    (output / "STUDY_GUIDE.json").write_text(json.dumps(guide, indent=2) + "\n", encoding="utf-8")

    if create_project:
        store = ProjectStore(source / "projects")
        existing = next((item for item in store.list_projects() if item["name"] == PROJECT_NAME), None)
        if existing:
            guide["project_id"] = existing["id"]
        else:
            models = [(item["filename"], (output / item["filename"]).read_bytes()) for item in versions]
            project = store.create_project(
                name=PROJECT_NAME, task="classification",
                dataset=("samples.csv", (output / "samples.csv").read_bytes()),
                manifest=(output / "manifest.json").read_bytes(),
                images=("images.zip", (output / "images.zip").read_bytes()),
                model=models[0], history_models=models[1:],
            )
            guide["project_id"] = project["id"]
            for number, item in enumerate(versions, start=1):
                store.set_version_note(project["id"], number,
                    f"Seed {item['seed']} · {item['stage']} checkpoint · epoch {item['epoch']}/80. Independent run of the same CNN architecture.")
    return guide


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cifar10_cnn_checkpoint_study"))
    parser.add_argument("--create-project", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    result = build_study(root, output, create_project=args.create_project)
    print(f"Prepared {len(result['versions'])} distinct models in {output}")
    if result.get("project_id"):
        print(f"Saved local project: {result['project_id']}")


if __name__ == "__main__":
    main()
