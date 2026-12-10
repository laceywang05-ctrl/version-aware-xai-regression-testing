"""Train nine related CNN designs on official 28x28 MNIST, 20 epochs each.

The official 60,000 training images are split 50,000/10,000 for training and
validation. Parent designs and checkpoints use validation only. All 10,000
official test images are evaluated after the nine designs have been chosen.
"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from xai_regression.neural_explanations import TorchImageClassifier, _torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mnist.npz"
OUTPUT = ROOT / "artifacts" / "progressive_mnist_cnn_evolution"
FEATURES = [f"pixel_{index}" for index in range(28 * 28)]
EPOCHS = 20
CHANGES = [
    ("basic_cnn", {}, "Initial two-convolution CNN"),
    ("batch_norm", {"batch_norm": True}, "Add batch normalization"),
    ("wider_channels", {"channels": (12, 24)}, "Increase channels from 8/16 to 12/24"),
    ("third_conv", {"third_conv": True}, "Add a third convolution"),
    ("light_augmentation", {"augmentation": True}, "Add light training-only rotation and translation"),
    ("dropout", {"dropout": 0.15}, "Add 15% dropout before classification"),
    ("weight_decay", {"weight_decay": 0.0001}, "Add Adam weight decay"),
    ("cosine_schedule", {"cosine_schedule": True}, "Add cosine learning-rate decay"),
    ("label_smoothing", {"label_smoothing": 0.05}, "Add mild label smoothing"),
]


def build_network(torch, config):
    first, second = config["channels"]
    layers = [torch.nn.Conv2d(1, first, 3, padding=1)]
    if config["batch_norm"]:
        layers.append(torch.nn.BatchNorm2d(first))
    layers.extend([torch.nn.ReLU(), torch.nn.MaxPool2d(2),
                   torch.nn.Conv2d(first, second, 3, padding=1)])
    if config["batch_norm"]:
        layers.append(torch.nn.BatchNorm2d(second))
    layers.append(torch.nn.ReLU())
    if config["third_conv"]:
        layers.append(torch.nn.Conv2d(second, second, 3, padding=1))
        if config["batch_norm"]:
            layers.append(torch.nn.BatchNorm2d(second))
        layers.append(torch.nn.ReLU())
    layers.extend([torch.nn.AdaptiveAvgPool2d((4, 4)), torch.nn.Flatten(),
                   torch.nn.Linear(second * 16, 32), torch.nn.ReLU()])
    if config["dropout"]:
        layers.append(torch.nn.Dropout(config["dropout"]))
    layers.append(torch.nn.Linear(32, 10))
    return torch.nn.Sequential(*layers)


def augment(torch, images):
    count = len(images)
    angle = (torch.rand(count) * 2 - 1) * math.radians(7)
    shift = (torch.rand(count, 2) * 2 - 1) * 0.075
    theta = torch.zeros(count, 2, 3, dtype=images.dtype)
    theta[:, 0, 0], theta[:, 0, 1] = angle.cos(), -angle.sin()
    theta[:, 1, 0], theta[:, 1, 1] = angle.sin(), angle.cos()
    theta[:, :, 2] = shift
    grid = torch.nn.functional.affine_grid(theta, images.size(), align_corners=False)
    return torch.nn.functional.grid_sample(images, grid, align_corners=False)


def validate(torch, network, loader, criterion):
    network.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            logits = network(images)
            correct += int((logits.argmax(1) == labels).sum())
            loss_sum += float(criterion(logits, labels)) * len(labels)
            total += len(labels)
    return correct / total, loss_sum / total


def train_version(torch, number, config, training, validation):
    torch.manual_seed(42)
    network = build_network(torch, config)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0015,
                                 weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS,
                                                           eta_min=0.00015)
                 if config["cosine_schedule"] else None)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    train_loader = torch.utils.data.DataLoader(
        training, batch_size=256, shuffle=True,
        generator=torch.Generator().manual_seed(42), num_workers=0)
    val_loader = torch.utils.data.DataLoader(validation, batch_size=512, num_workers=0)
    best_score, best_loss, best_epoch, best_weights = -1.0, float("inf"), 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        network.train()
        for images, labels in train_loader:
            if config["augmentation"]:
                images = augment(torch, images)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(network(images), labels)
            loss.backward()
            optimizer.step()
        score, val_loss = validate(torch, network, val_loader, criterion)
        history.append({"epoch": epoch, "validation_accuracy": round(score, 6),
                        "validation_loss": round(val_loss, 6)})
        if score > best_score or (score == best_score and val_loss < best_loss):
            best_score, best_loss, best_epoch = score, val_loss, epoch
            best_weights = deepcopy(network.state_dict())
        if scheduler:
            scheduler.step()
        if epoch in {1, 5, 10, 15, 20}:
            print(f"V{number} epoch {epoch:02d}/{EPOCHS}: validation={score:.4%}; "
                  f"best={best_score:.4%} at epoch {best_epoch}", flush=True)
    network.load_state_dict(best_weights)
    network.eval()
    return network, best_epoch, best_score, best_loss, history


def write_data(x_test, y_test):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(x_test.reshape(len(x_test), -1), columns=FEATURES)
    frame.insert(0, "sample_id", [f"mnist-{index:05d}" for index in range(len(x_test))])
    audit_indices = set(np.linspace(0, len(x_test) - 1, 48, dtype=int).tolist())
    # The dashboard accepts at most 1,000 images in one archive. Reserve space
    # for every fixed explanation-audit row, then distribute the remaining 952.
    preview_indices = audit_indices | set(np.linspace(0, len(x_test) - 1, 952, dtype=int).tolist())
    frame.insert(1, "image_filename", [f"mnist/mnist-{index:05d}.png"
                                       if index in preview_indices else ""
                                       for index in range(len(x_test))])
    frame["target"] = y_test
    frame.to_csv(OUTPUT / "samples.csv", index=False)
    with ZipFile(OUTPUT / "images.zip", "w", compression=ZIP_DEFLATED) as archive:
        for index in sorted(preview_indices):
            buffer = BytesIO()
            Image.fromarray(x_test[index]).save(buffer, format="PNG")
            archive.writestr(f"mnist/mnist-{index:05d}.png", buffer.getvalue())
    manifest = {
        "task": "classification", "label_column": "target", "id_column": "sample_id",
        "image_column": "image_filename", "image_shape": [28, 28],
        "feature_columns": FEATURES,
        "class_names": {str(index): f"digit {index}" for index in range(10)},
        "dataset_note": "Official MNIST: 50,000 train, 10,000 validation, all 10,000 official test images; up to 1,000 image previews include all 48 explanation-audit rows.",
        "trusted_model_files": True, "explanation_method": "grad_cam",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def save_progress(records):
    path = OUTPUT / "training_progress.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"completed_versions": records}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    torch = _torch()
    torch.set_num_threads(4)
    with np.load(SOURCE) as archive:
        x_train, y_train = archive["x_train"], archive["y_train"]
        x_test, y_test = archive["x_test"], archive["y_test"]
    if x_train.shape != (60000, 28, 28) or x_test.shape != (10000, 28, 28):
        raise ValueError("Expected the official 60,000/10,000 MNIST image arrays.")
    indices = np.arange(len(y_train))
    train_indices, val_indices = train_test_split(
        indices, test_size=10000, stratify=y_train, random_state=42)
    if not (OUTPUT / "samples.csv").exists():
        write_data(x_test, y_test)
    def dataset(rows):
        return torch.utils.data.TensorDataset(
            torch.tensor(x_train[rows, None, :, :] / 255, dtype=torch.float32),
            torch.tensor(y_train[rows], dtype=torch.long))
    training, validation = dataset(train_indices), dataset(val_indices)
    base = {"channels": (8, 16), "batch_norm": False, "third_conv": False,
            "augmentation": False, "dropout": 0.0, "weight_decay": 0.0,
            "cosine_schedule": False, "label_smoothing": 0.0}
    progress_path = OUTPUT / "training_progress.json"
    records = json.loads(progress_path.read_text())["completed_versions"] if progress_path.exists() else []
    configs = {record["version"]: record["configuration"] for record in records}
    for version, (slug, patch, description) in enumerate(CHANGES, start=1):
        if version <= len(records):
            if not (OUTPUT / records[version - 1]["filename"]).is_file():
                raise ValueError(f"Saved V{version} model is missing; cannot resume safely.")
            continue
        parent = (max(records, key=lambda item: (item["best_validation_accuracy"],
                                                  -item["best_validation_loss"]))["version"]
                  if records else None)
        config = dict(configs[parent]) if parent else dict(base)
        config.update(patch)
        configs[version] = config
        print(f"Starting V{version} from {'V' + str(parent) if parent else 'initial design'}: {description}", flush=True)
        network, best_epoch, accuracy, loss, history = train_version(
            torch, version, config, training, validation)
        filename = f"model_v{version:02d}_{slug}" + (f"_from_v{parent:02d}" if parent else "") + ".joblib"
        wrapper = TorchImageClassifier(network, (28, 28), list(range(10)), scale=255.0)
        joblib.dump(wrapper, OUTPUT / filename)
        record = {
            "version": version, "parent_version": parent, "filename": filename,
            "change": description, "training_epochs": EPOCHS,
            "saved_checkpoint_epoch": best_epoch,
            "best_validation_accuracy": round(accuracy, 6),
            "best_validation_loss": round(loss, 6),
            "architecture_parameters": sum(parameter.numel() for parameter in network.parameters()),
            "configuration": config, "training_history": history,
        }
        records.append(record)
        save_progress(records)
        print(f"Saved V{version}: best validation={accuracy:.4%}; checkpoint epoch={best_epoch}", flush=True)

    # The official test set is first scored after all designs and parents are fixed.
    test_features = pd.read_csv(OUTPUT / "samples.csv", usecols=FEATURES)[FEATURES]
    for record in records:
        model = joblib.load(OUTPUT / record["filename"])
        predicted = model.predict(test_features)
        record["official_test_accuracy"] = round(float(accuracy_score(y_test, predicted)), 6)
        record["official_test_macro_f1"] = round(float(f1_score(y_test, predicted, average="macro")), 6)
        print(f"V{record['version']} official test accuracy={record['official_test_accuracy']:.4%}", flush=True)
    guide = {
        "purpose": "Nine related CNN design versions trained on official 28x28 MNIST; staged demonstration, not historical releases.",
        "source": SOURCE.name,
        "training_rows": len(train_indices), "validation_rows": len(val_indices),
        "official_test_rows": len(x_test), "training_epochs_per_version": EPOCHS,
        "parent_policy": "Best earlier validation accuracy; lower validation loss breaks ties. Test rows never choose parents.",
        "checkpoint_policy": "Each design trains from a fixed random initialization for all 20 epochs; save its best validation checkpoint.",
        "explanation_method": "Grad-CAM from the final convolutional layer",
        "version_order": records,
    }
    (OUTPUT / "TIMELINE_GUIDE.json").write_text(json.dumps(guide, indent=2) + "\n", encoding="utf-8")
    columns = ["version", "parent_version", "filename", "change", "training_epochs",
               "saved_checkpoint_epoch", "best_validation_accuracy", "official_test_accuracy"]
    pd.DataFrame([{name: record[name] for name in columns} for record in records]).to_csv(
        OUTPUT / "VERSION_LINEAGE.csv", index=False)
    print(f"Completed nine official MNIST CNN versions in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
