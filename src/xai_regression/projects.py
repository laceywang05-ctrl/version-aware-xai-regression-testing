"""Persistent local projects with a fixed evaluation set and version history."""

from __future__ import annotations

import json
import csv
import hashlib
import re
import threading
from collections import Counter
from io import BytesIO, StringIO
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score

from xai_regression.provenance import artifact_fingerprint
from xai_regression.regression_comparison import _paired_mean_bootstrap_interval, _regression_metrics, parse_regression_manifest
from xai_regression.upload_comparison import (
    IMAGE_MEDIA_TYPES,
    MAX_IMAGE_BYTES,
    _json_value,
    load_uploaded_dataset,
    load_uploaded_images,
    load_uploaded_model,
    parse_manifest,
    validate_model_features,
    _tabular_shap_summary,
    _tabular_lime_summary,
    _model_explanations,
    _explanation_similarity,
    _exact_mcnemar_p,
)

MAX_PROJECT_ARCHIVE_BYTES = 200 * 1024 * 1024
REVIEW_STATUSES = ("unreviewed", "needs_review", "investigating", "resolved", "accepted_risk")
MAX_REVIEW_NOTES = 10000
MAX_REVIEW_FILE_BYTES = 8 * 1024 * 1024
DECISION_STATUSES = ("approved", "needs_work", "deferred")
MAX_DECISION_EVENTS = 1000
MAX_DECISION_FILE_BYTES = 1024 * 1024
TABULAR_EXPLANATION_METHODS = ("auto", "tree_shap", "lime")


def _selected_explanation_method(value: str) -> str:
    if value not in TABULAR_EXPLANATION_METHODS:
        raise ValueError("Choose Auto, Tree SHAP, or LIME for tabular classification explanations.")
    return value


def _review_rows(records: list[list[dict]], baseline: int, target: int) -> tuple[dict, list[dict]]:
    """Triage saved classification predictions against the chosen reference."""
    if not 1 <= baseline < target <= len(records):
        raise ValueError("Choose a saved baseline earlier than the latest version.")
    rows = []
    counts = {"persistent_wrong": 0, "regressed": 0, "relapsed": 0, "improved": 0}
    classes: dict[str, dict] = {}
    for aligned in zip(*(record for record in records[:target]), strict=True):
        first = aligned[0]
        if any(item["sample_id"] != first["sample_id"] or item["actual"] != first["actual"] for item in aligned):
            raise ValueError("Saved version predictions are not aligned to the project dataset.")
        actual = first["actual"]
        correct = [item["prediction"] == actual for item in aligned]
        before, after = correct[baseline - 1], correct[target - 1]
        label = str(actual)
        class_item = classes.setdefault(label, {"label": label, "total": 0, "regressed": 0, "improved": 0, "latest_wrong": 0})
        class_item["total"] += 1
        class_item["latest_wrong"] += not after
        if before and not after:
            category = "regressed"
        elif not before and after:
            category = "improved"
        elif not after and any(correct):
            category = "relapsed"
        elif not after:
            category = "persistent_wrong"
        else:
            continue
        counts[category] += 1
        if category == "regressed":
            class_item["regressed"] += 1
        if category == "improved":
            class_item["improved"] += 1
        rows.append({
            "category": category, "sample_id": first["sample_id"], "actual": actual,
            "baseline_prediction": aligned[baseline - 1]["prediction"],
            "latest_prediction": aligned[target - 1]["prediction"],
            "earlier_correct_versions": [index + 1 for index, value in enumerate(correct[:target - 1]) if value],
        })
    order = {"regressed": 0, "relapsed": 1, "persistent_wrong": 2, "improved": 3}
    rows.sort(key=lambda item: order[item["category"]])
    examples = []
    for category in order:
        examples.extend([row for row in rows if row["category"] == category][:8])
    summary = {"baseline_version": baseline, "target_version": target, "counts": counts,
               "classes": sorted(classes.values(), key=lambda item: (-item["regressed"], -item["latest_wrong"], item["label"])),
               "total": len(rows), "examples": examples}
    return summary, rows


def _paired_evidence(task: str, old_rows: list[dict], new_rows: list[dict]) -> dict:
    """Calculate paired evidence from the same saved, labelled sample rows."""
    if not old_rows or len(old_rows) != len(new_rows) or any(
        old["sample_id"] != new["sample_id"] or old["actual"] != new["actual"]
        for old, new in zip(old_rows, new_rows)
    ):
        raise ValueError("Saved version predictions are not aligned to the project dataset.")
    if task == "classification":
        differences = np.asarray([
            int(new["prediction"] == new["actual"]) - int(old["prediction"] == old["actual"])
            for old, new in zip(old_rows, new_rows)
        ], dtype=float)
        improved = int(np.count_nonzero(differences > 0))
        regressed = int(np.count_nonzero(differences < 0))
        test = "exact_mcnemar"
        p_value = _exact_mcnemar_p(regressed, improved)
    elif task == "regression":
        differences = np.asarray([
            abs(new["prediction"] - new["actual"]) - abs(old["prediction"] - old["actual"])
            for old, new in zip(old_rows, new_rows)
        ], dtype=float)
        if not np.isfinite(differences).all():
            raise ValueError("Saved regression predictions contain non-finite errors.")
        improved = int(np.count_nonzero(differences < -1e-12))
        regressed = int(np.count_nonzero(differences > 1e-12))
        test = "two_sided_sign"
        p_value = _exact_mcnemar_p(improved, regressed)
    else:
        raise ValueError("Unknown project task.")
    lower, upper = _paired_mean_bootstrap_interval(differences)
    return {"metric_change": float(differences.mean()), "ci_lower": lower, "ci_upper": upper,
            "confidence": 0.95, "bootstrap_resamples": 5000,
            "test": test, "p_value": p_value, "discordant": improved + regressed,
            "improved": improved, "regressed": regressed,
            "note": ("McNemar's exact two-sided test uses wrong-to-correct and correct-to-wrong counts."
                     if task == "classification" else
                     "The two-sided sign test uses counts of lower and higher absolute error; ties are excluded.")}


def _holm_p_values(values: list[float]) -> list[float]:
    """Step-down family-wise correction for one target against many versions."""
    adjusted = [1.0] * len(values)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=lambda item: values[item])):
        previous = max(previous, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = previous
    return adjusted


def _prediction_digest(rows: list[dict]) -> str:
    """Hash the saved prediction content independently of JSON whitespace."""
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _explanation_digest(value: dict) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_tabular_explanation(summary: object, method: str, feature_names: list[str],
                                  recorded_digest: str | None) -> bool:
    """Validate a saved ranking; return whether a creation-time digest exists."""
    if not isinstance(summary, dict) or type(summary.get("available")) is not bool:
        raise ValueError(f"{method} cache has no valid availability flag.")
    if not isinstance(summary.get("note"), str) or not summary["note"]:
        raise ValueError(f"{method} cache has no explanation note.")
    rows = summary.get("features")
    if not isinstance(rows, list):
        raise ValueError(f"{method} cache has no feature ranking.")
    if summary["available"]:
        if summary.get("method") != method or len(rows) != len(feature_names):
            raise ValueError(f"{method} cache has an unexpected method or feature count.")
        names = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("feature"), str):
                raise ValueError(f"{method} cache has an invalid feature row.")
            value = row.get("importance")
            if type(value) not in (int, float) or not np.isfinite(value) or (method != "permutation" and value < 0):
                raise ValueError(f"{method} cache has an invalid importance value.")
            names.append(row["feature"])
        if len(set(names)) != len(names) or set(names) != set(feature_names):
            raise ValueError(f"{method} cache does not match the saved dataset features.")
    elif method == "permutation" or summary.get("method") != "unavailable" or rows:
        raise ValueError(f"{method} cache has an invalid unavailable result.")
    if recorded_digest is not None and (not isinstance(recorded_digest, str) or
                                        _explanation_digest(summary) != recorded_digest):
        raise ValueError(f"{method} cache differs from the recorded SHA-256.")
    return recorded_digest is not None


def _validate_image_explanation(summary: object, sample_ids: list[str], recorded_digest: str | None) -> bool:
    if not isinstance(summary, dict) or summary.get("sample_ids") != sample_ids:
        raise ValueError("Image explanation cache is not aligned with saved samples.")
    if not all(isinstance(summary.get(key), str) and summary[key] for key in ("method", "label", "note")):
        raise ValueError("Image explanation cache has invalid method details.")
    maps = summary.get("maps")
    if not isinstance(maps, list) or len(maps) != len(sample_ids):
        raise ValueError("Image explanation cache has an invalid map count.")
    for image_map in maps:
        if image_map is None:
            continue
        if not isinstance(image_map, list) or not 1 <= len(image_map) <= 8:
            raise ValueError("Image explanation cache has an invalid map shape.")
        width = len(image_map[0]) if isinstance(image_map[0], list) else 0
        if not 1 <= width <= 8 or any(
            not isinstance(row, list) or len(row) != width or any(
                type(value) not in (int, float) or not np.isfinite(value) for value in row
            ) for row in image_map
        ):
            raise ValueError("Image explanation cache has invalid or non-finite map values.")
    if recorded_digest is not None and (not isinstance(recorded_digest, str) or
                                        _explanation_digest(summary) != recorded_digest):
        raise ValueError("Image explanation cache differs from the recorded SHA-256.")
    return recorded_digest is not None


def _target_slice_groups(rows: list[dict]) -> list[dict]:
    """Stable target-value thirds; equal target values always stay together."""
    values = np.asarray([float(row["actual"]) for row in rows], dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Saved regression targets must be finite and nonempty.")
    lower, upper = np.quantile(values, [1 / 3, 2 / 3])
    groups = []
    constant_target = bool(np.all(values == values[0]))
    for slice_id, title, indices in (
        ("low", "Lower targets", np.flatnonzero(values <= lower)),
        ("middle", "Middle targets", np.flatnonzero((values > lower) & (values <= upper))),
        ("high", "Higher targets", np.flatnonzero(values > upper)),
    ):
        if indices.size:
            members = values[indices]
            groups.append({"id": slice_id, "label": "All targets" if constant_target else title,
                           "indices": indices.tolist(), "actual_min": float(members.min()),
                           "actual_max": float(members.max())})
    return groups


def _slice_diagnostics(task: str, old_rows: list[dict], new_rows: list[dict]) -> list[dict]:
    """Compare the same rows within actual classes or target-value thirds."""
    if task == "classification":
        grouped = {}
        for index, row in enumerate(old_rows):
            grouped.setdefault(str(row["actual"]), []).append(index)
        groups = [{"id": label, "label": label, "indices": indices}
                  for label, indices in sorted(grouped.items())]
    elif task == "regression":
        groups = _target_slice_groups(old_rows)
    else:
        raise ValueError("Unknown project task.")
    result = []
    for group in groups:
        indices = group["indices"]
        if task == "classification":
            old_values = np.asarray([old_rows[i]["prediction"] == old_rows[i]["actual"] for i in indices], dtype=int)
            new_values = np.asarray([new_rows[i]["prediction"] == new_rows[i]["actual"] for i in indices], dtype=int)
            improved = int(np.count_nonzero((old_values == 0) & (new_values == 1)))
            regressed = int(np.count_nonzero((old_values == 1) & (new_values == 0)))
            before, after = float(old_values.mean()), float(new_values.mean())
        else:
            old_values = np.asarray([abs(old_rows[i]["prediction"] - old_rows[i]["actual"]) for i in indices], dtype=float)
            new_values = np.asarray([abs(new_rows[i]["prediction"] - new_rows[i]["actual"]) for i in indices], dtype=float)
            improved = int(np.count_nonzero(new_values < old_values - 1e-12))
            regressed = int(np.count_nonzero(new_values > old_values + 1e-12))
            before, after = float(old_values.mean()), float(new_values.mean())
        result.append({"id": group["id"], "label": group["label"], "count": len(indices),
                       "baseline": before, "candidate": after, "change": after - before,
                       "improved": improved, "regressed": regressed,
                       "p_value": _exact_mcnemar_p(improved, regressed),
                       **({"actual_min": group["actual_min"], "actual_max": group["actual_max"]}
                          if task == "regression" else {})})
    for item, adjusted in zip(result, _holm_p_values([item["p_value"] for item in result])):
        item["holm_p"] = adjusted
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_csv_cell(value: object) -> str:
    text = str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _safe_name(name: str) -> str:
    value = name.strip()
    if not value or len(value) > 100 or any(ord(char) < 32 for char in value):
        raise ValueError("Project name must contain 1 to 100 printable characters.")
    return value


def _features_and_labels(task: str, dataset: tuple[str, bytes], manifest_bytes: bytes):
    contract = parse_manifest(manifest_bytes) if task == "classification" else parse_regression_manifest(manifest_bytes)
    frame = load_uploaded_dataset(dataset[1], dataset[0])
    if contract.label_column not in frame:
        raise ValueError(f"Dataset is missing label column: {contract.label_column}.")
    if contract.id_column and contract.id_column not in frame:
        raise ValueError(f"Dataset is missing id column: {contract.id_column}.")
    image_column = getattr(contract, "image_column", None)
    if image_column and image_column not in frame:
        raise ValueError(f"Dataset is missing image column: {image_column}.")
    excluded = {contract.label_column, contract.id_column, image_column}
    names = list(contract.feature_columns) if contract.feature_columns else [str(column) for column in frame.columns if column not in excluded]
    missing = [name for name in names if name not in frame]
    if missing:
        raise ValueError("Dataset is missing feature columns: " + ", ".join(missing[:10]))
    if not names:
        raise ValueError("No model feature columns were selected.")
    ids = frame[contract.id_column].tolist() if contract.id_column else list(range(len(frame)))
    if len({str(_json_value(value)) for value in ids}) != len(ids):
        raise ValueError("Sample IDs must be unique for a version timeline.")
    return contract, frame.loc[:, names], frame[contract.label_column].to_numpy(), [str(_json_value(value)) for value in ids]


def _saved_actual_matches(saved: object, expected: object, task: str) -> bool:
    """Allow CSV float parsing to differ by a few ulps across platforms."""
    if task != "regression":
        return saved == expected
    if isinstance(saved, bool) or not isinstance(saved, (int, float)):
        return False
    try:
        return bool(np.isfinite(saved) and np.isclose(saved, expected, rtol=1e-12, atol=1e-12))
    except (TypeError, ValueError):
        return False


def _score(task: str, model_file: tuple[str, bytes], features, labels, ids) -> dict:
    model = load_uploaded_model(model_file[1], model_file[0])
    validate_model_features(model, features)
    try:
        predictions = np.asarray(model.predict(features))
    except Exception as error:
        raise ValueError("The model could not predict on this project's fixed dataset.") from error
    if predictions.shape != labels.shape:
        raise ValueError("The model must return one prediction per dataset row.")
    if task == "regression":
        try:
            actual = labels.astype(float)
            predicted = predictions.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("Regression labels and predictions must be numeric.") from error
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError("Regression labels and predictions must be finite.")
        metrics = _regression_metrics(actual, predicted)
        rows = [{"sample_id": ids[i], "actual": float(actual[i]), "prediction": float(predicted[i])} for i in range(len(ids))]
        class_metrics = []
    else:
        actual = [str(_json_value(value)) for value in labels]
        predicted = [str(_json_value(value)) for value in predictions]
        metrics = {
            "accuracy": float(np.mean(np.asarray(actual) == np.asarray(predicted))),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        }
        class_metrics = []
        for label in dict.fromkeys(actual):
            mask = np.asarray(actual) == label
            class_metrics.append({"label": label, "count": int(mask.sum()), "accuracy": float(np.mean(np.asarray(predicted)[mask] == label))})
        rows = [{"sample_id": ids[i], "actual": actual[i], "prediction": predicted[i]} for i in range(len(ids))]
    return {"metrics": metrics, "class_metrics": class_metrics, "predictions": rows}


def _compare_explanation_rankings(reference: dict, candidate: dict) -> dict:
    """Compare two global rankings from the same method on identical features."""
    if not reference.get("available") or not candidate.get("available"):
        return {"available": False, "reason": "This method is unavailable for one or both versions."}
    first = {item["feature"]: float(item["importance"]) for item in reference["features"]}
    second = {item["feature"]: float(item["importance"]) for item in candidate["features"]}
    if first.keys() != second.keys() or not first:
        return {"available": False, "reason": "The saved feature sets do not match."}
    names = sorted(first)
    values_first = np.array([first[name] for name in names])
    values_second = np.array([second[name] for name in names])
    if not np.isfinite(values_first).all() or not np.isfinite(values_second).all():
        return {"available": False, "reason": "The saved feature importances are not finite."}
    active_first = sorted((name for name in names if first[name] > 0), key=lambda name: (-first[name], name))[:5]
    active_second = sorted((name for name in names if second[name] > 0), key=lambda name: (-second[name], name))[:5]
    shared = len(set(active_first) & set(active_second))
    overlap_total = max(len(active_first), len(active_second))
    correlation = None
    if len(names) >= 2 and np.ptp(values_first) > 0 and np.ptp(values_second) > 0:
        value = float(spearmanr(values_first, values_second).statistic)
        if np.isfinite(value):
            correlation = value
    return {"available": True, "rank_correlation": correlation,
            "top_feature_overlap": shared if overlap_total else None,
            "top_feature_total": overlap_total if overlap_total else None}


def _regression_permutation_summary(model, features, labels, *, row_limit: int = 64,
                                    feature_limit: int = 50, repeats: int = 3) -> dict:
    """Measure bounded MAE permutation importance on fixed project rows.

    Every saved version receives the same rows and feature permutations, so
    differences in the timeline come from the models rather than random draws.
    """
    indices = np.linspace(0, len(features) - 1, min(len(features), row_limit), dtype=int)
    selected = features.iloc[indices].copy()
    actual = np.asarray(labels, dtype=float)[indices]

    def mae(frame):
        try:
            prediction = np.asarray(model.predict(frame), dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("The model could not predict numeric values for permutation importance.") from error
        if prediction.shape != actual.shape or not np.isfinite(prediction).all():
            raise ValueError("The model returned invalid predictions for permutation importance.")
        return float(np.mean(np.abs(prediction - actual)))

    baseline = mae(selected)
    rows = []
    for column in selected.columns[:feature_limit]:
        increases = []
        for repeat in range(repeats):
            permuted = selected.copy()
            # Seed each column by its position: a saved model cannot change the
            # perturbations that another version sees for the same feature.
            generator = np.random.default_rng(311 + selected.columns.get_loc(column) * repeats + repeat)
            permuted[column] = generator.permutation(selected[column].to_numpy())
            increases.append(mae(permuted) - baseline)
        rows.append({"feature": str(column), "importance": float(np.mean(increases))})
    rows.sort(key=lambda row: (-row["importance"], row["feature"]))
    return {"available": True, "method": "permutation", "features": rows,
            "rows": len(selected), "repeats": repeats, "truncated": len(features.columns) > feature_limit,
            "note": "Importance is the change in MAE after shuffling one feature; negative values can occur with sampling noise."}


def _small_image_map(value: object) -> list[list[float]] | None:
    """Bound saved image maps to at most 8 by 8 cells per sample."""
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        return None
    rows = np.array_split(array, min(array.shape[0], 8), axis=0)
    compact = [[round(float(np.mean(cell)), 4) for cell in np.array_split(row, min(array.shape[1], 8), axis=1)] for row in rows]
    return compact


def _display_image_map(value: object) -> list[list[float]] | None:
    """Keep up to 32 by 32 spatial cells for the visible explanation map."""
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        return None
    rows = np.array_split(array, min(array.shape[0], 32), axis=0)
    return [[round(float(np.mean(cell)), 5) for cell in np.array_split(row, min(array.shape[1], 32), axis=1)] for row in rows]


class ProjectStore:
    """Store trusted local model files and evaluation snapshots outside the web root."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._image_names: dict[str, dict[str, str]] = {}

    def _directory(self, project_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", project_id):
            raise ValueError("Invalid project ID.")
        directory = self.root / project_id
        if not (directory / "project.json").is_file():
            raise ValueError("Project not found.")
        return directory

    def _read(self, directory: Path) -> dict:
        return json.loads((directory / "project.json").read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, value: object) -> None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def list_projects(self) -> list[dict]:
        projects = []
        for path in self.root.glob("*/project.json"):
            try:
                projects.append(self._read(path.parent))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(projects, key=lambda item: item["created_at"])

    def list_deleted_projects(self) -> list[dict]:
        """List recoverable projects moved out of the active library."""
        trash = self.root / ".trash"
        projects = []
        if trash.is_symlink():
            raise ValueError("Project trash path is invalid.")
        for path in trash.glob("*/project.json"):
            try:
                projects.append(self._read(path.parent))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(projects, key=lambda item: item.get("deleted_at", ""), reverse=True)

    def delete_project(self, project_id: str) -> dict:
        """Move a project and its saved files to local recoverable trash."""
        with self._lock:
            directory = self._directory(project_id)
            if directory.is_symlink():
                raise ValueError("Project directory is invalid.")
            trash = self.root / ".trash"
            if trash.is_symlink():
                raise ValueError("Project trash path is invalid.")
            trash.mkdir(exist_ok=True)
            destination = trash / project_id
            if destination.exists():
                raise ValueError("A deleted copy of this project already exists.")
            metadata = self._read(directory)
            directory.rename(destination)
            metadata["deleted_at"] = _now()
            self._write(destination / "project.json", metadata)
            self._image_names.pop(project_id, None)
            return metadata

    def restore_deleted_project(self, project_id: str) -> dict:
        """Return a deleted project to the active library without rerunning models."""
        if not re.fullmatch(r"[0-9a-f]{32}", project_id):
            raise ValueError("Invalid project ID.")
        with self._lock:
            trash = self.root / ".trash"
            if trash.is_symlink():
                raise ValueError("Project trash path is invalid.")
            source = trash / project_id
            if source.is_symlink() or not (source / "project.json").is_file():
                raise ValueError("Deleted project not found.")
            destination = self.root / project_id
            if destination.exists():
                raise ValueError("An active project with this ID already exists.")
            metadata = self._read(source)
            source.rename(destination)
            metadata.pop("deleted_at", None)
            self._write(destination / "project.json", metadata)
            return metadata

    def rename_project(self, project_id: str, name: str) -> dict:
        """Change only the display name; saved evidence and the project ID stay fixed."""
        if not isinstance(name, str):
            raise ValueError("Project name must be text.")
        name = _safe_name(name)
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            metadata["name"] = name
            self._write(directory / "project.json", metadata)
            return metadata

    def set_archived(self, project_id: str, archived: bool) -> dict:
        """Hide a project from the active work queue without removing any files."""
        if type(archived) is not bool:
            raise ValueError("Archived must be true or false.")
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            metadata["archived"] = archived
            metadata["archived_at"] = _now() if archived else None
            self._write(directory / "project.json", metadata)
            return metadata

    def portfolio_overview(self) -> list[dict]:
        """Summarise saved projects without loading models or rerunning predictions."""
        rows = []
        for metadata in self.list_projects():
            versions = metadata["versions"]
            if not versions:
                continue
            latest = versions[-1]
            baseline_number = int(metadata.get("baseline_version", 1))
            baseline = versions[baseline_number - 1]
            metric_name = "mae" if metadata["task"] == "regression" else "accuracy"
            baseline_value = baseline["metrics"][metric_name]
            latest_value = latest["metrics"][metric_name]
            directory = self._directory(metadata["id"])
            decision_error = False
            try:
                events = self._decision_events(directory, len(versions))
            except (OSError, ValueError, json.JSONDecodeError):
                events = []
                decision_error = True
            latest_decision = next((event for event in reversed(events)
                                    if event["candidate_version"] == latest["number"]), None)
            decision = None
            if latest_decision:
                try:
                    current = (
                        latest_decision["baseline_version"] == baseline_number
                        and latest_decision["snapshot"] == self._decision_snapshot(
                            directory, metadata,
                            latest_decision["baseline_version"], latest["number"])
                    )
                except (OSError, ValueError, KeyError):
                    current = False
                    decision_error = True
                decision = {"status": latest_decision["status"], "current": current,
                            "created_at": latest_decision["created_at"],
                            "baseline_version": latest_decision["baseline_version"]}
            review_error = False
            try:
                notes = self._read_review_notes(directory)
                if not isinstance(notes, dict) or len(notes) > MAX_REVIEW_NOTES or any(
                    not isinstance(entry, dict) or entry.get("status") not in REVIEW_STATUSES
                    for entry in notes.values()
                ):
                    raise ValueError("Project review notes have an invalid format.")
                open_reviews = sum(entry["status"] in {"needs_review", "investigating"}
                                   for entry in notes.values())
            except (OSError, ValueError, json.JSONDecodeError):
                open_reviews = 0
                review_error = True
            archived = metadata.get("archived", False)
            needs_attention = (not archived and (review_error or decision_error or open_reviews > 0 or (
                len(versions) > 1 and (not decision or not decision["current"] or decision["status"] != "approved"))))
            rows.append({
                "id": metadata["id"], "name": metadata["name"], "task": metadata["task"],
                "archived": archived, "archived_at": metadata.get("archived_at"),
                "sample_count": metadata["sample_count"], "dataset": metadata["dataset"]["filename"],
                "version_count": len(versions), "baseline_version": baseline_number,
                "latest_version": latest["number"], "latest_filename": latest["filename"],
                "latest_at": latest["created_at"], "metric_name": metric_name,
                "baseline_metric": baseline_value, "latest_metric": latest_value,
                "metric_change": latest_value - baseline_value,
                "improved": latest_value > baseline_value if metric_name == "accuracy" else latest_value < baseline_value,
                "metric_history": [{"version": version["number"], "value": version["metrics"][metric_name]}
                                   for version in versions],
                "decision": decision, "decision_error": decision_error,
                "open_reviews": open_reviews, "review_error": review_error,
                "needs_attention": needs_attention,
            })
        return rows

    def review_board(self) -> list[dict]:
        """Combine saved candidate evidence across projects, isolating damaged projects.

        This reads saved predictions and review notes. It never deserializes a
        model or treats a descriptive change as an automatic release decision.
        """
        board = []
        for project in self.portfolio_overview():
            row = {
                "id": project["id"], "name": project["name"], "task": project["task"],
                "archived": project["archived"], "sample_count": project["sample_count"],
                "version_count": project["version_count"], "baseline_version": project["baseline_version"],
                "latest_version": project["latest_version"], "latest_filename": project["latest_filename"],
                "latest_at": project["latest_at"], "decision": project["decision"],
                "decision_error": project["decision_error"], "open_reviews": project["open_reviews"],
                "review_error": project["review_error"], "needs_attention": project["needs_attention"],
                "metric_name": project["metric_name"], "baseline_metric": project["baseline_metric"],
                "latest_metric": project["latest_metric"], "metric_change": project["metric_change"],
                "candidate": None, "error": None,
            }
            if project["version_count"] > 1:
                try:
                    report = self.candidate_check(project["id"])
                    versions = self.get_project(project["id"])["versions"]
                    previous = versions[-2]
                    metric_name = row["metric_name"]
                    weakest = min(report["classes"], key=lambda item: (item["candidate_accuracy"], item["label"])) if report["classes"] else None
                    row["candidate"] = {
                        "improved": report["samples"]["improved"],
                        "regressed": report["samples"]["regressed"],
                        "unchanged": report["samples"]["unchanged"],
                        "previous_version": previous["number"],
                        "previous_metric": previous["metrics"][metric_name],
                        "change_from_previous": row["latest_metric"] - previous["metrics"][metric_name],
                        "changed_reviews": report["reviews"]["changed_count"],
                        "weakest_class": {"label": weakest["label"], "accuracy": weakest["candidate_accuracy"],
                                          "count": weakest["count"]} if weakest else None,
                    }
                except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
                    row["error"] = str(error)
                    row["needs_attention"] = not row["archived"]
            board.append(row)
        return board

    def get_project(self, project_id: str) -> dict:
        return self._read(self._directory(project_id))

    def audit_projects(self) -> dict:
        """Inspect each local project independently, including unreadable metadata."""
        checked_at = _now()
        projects = []
        for directory in self.root.iterdir():
            if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", directory.name):
                continue
            project_id = directory.name
            try:
                result = self.audit_project(project_id)
                metadata = self._read(directory)
                problems = [item for item in result["checks"] if item["status"] == "failed"]
                projects.append({
                    "id": project_id, "name": result["project_name"], "task": metadata["task"],
                    "archived": metadata.get("archived", False), "version_count": len(metadata["versions"]),
                    "status": result["status"], "failed_count": result["failed_count"],
                    "legacy_count": result["legacy_count"], "problems": problems[:5],
                    "additional_problem_count": max(0, len(problems) - 5),
                })
            except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
                projects.append({
                    "id": project_id, "name": f"Unreadable project {project_id[:8]}", "task": None,
                    "archived": False, "version_count": None, "status": "failed",
                    "failed_count": 1, "legacy_count": 0,
                    "problems": [{"item": "Project metadata", "status": "failed", "detail": str(error)}],
                    "additional_problem_count": 0,
                })
        priority = {"failed": 0, "limited": 1, "verified": 2}
        projects.sort(key=lambda item: (priority[item["status"]], item["name"].casefold(), item["id"]))
        return {"checked_at": checked_at, "summary": {
            "total": len(projects), "failed": sum(item["status"] == "failed" for item in projects),
            "limited": sum(item["status"] == "limited" for item in projects),
            "verified": sum(item["status"] == "verified" for item in projects),
        }, "projects": projects,
            "note": "Checks saved local evidence only. It does not execute models or prove artifact origin."}

    def audit_project(self, project_id: str) -> dict:
        """Check saved evidence without loading or executing any serialized model."""
        directory = self._directory(project_id)
        metadata = self._read(directory)
        checks = []

        def check_file(filename: str, label: str, expected: str | None, *, record_unhashed: bool = True) -> bytes | None:
            path = directory / filename
            if not path.is_file():
                checks.append({"item": label, "status": "failed", "detail": f"Missing {filename}."})
                return None
            try:
                payload = path.read_bytes()
            except OSError as error:
                checks.append({"item": label, "status": "failed", "detail": f"Could not read {filename}: {error}."})
                return None
            actual = hashlib.sha256(payload).hexdigest()
            if expected and actual != expected:
                checks.append({"item": label, "status": "failed", "detail": "Saved bytes differ from the recorded SHA-256.",
                               "expected_sha256": expected, "actual_sha256": actual})
            elif expected:
                checks.append({"item": label, "status": "verified", "detail": f"SHA-256 matches; {len(payload)} bytes.", "sha256": actual})
            elif record_unhashed:
                checks.append({"item": label, "status": "legacy", "detail": f"File exists ({len(payload)} bytes); no upload-time SHA-256 was saved."})
            return payload

        dataset_meta = metadata.get("dataset", {})
        dataset = check_file("dataset.csv", "Labelled dataset", dataset_meta.get("sha256"))
        manifest = check_file("manifest.json", "Column manifest", metadata.get("manifest_sha256"))
        images = None
        if metadata.get("images_sha256") or (directory / "images.zip").exists():
            images = check_file("images.zip", "Sample image archive", metadata.get("images_sha256"))
            if images is not None:
                try:
                    with ZipFile(BytesIO(images)) as archive:
                        damaged = archive.testzip()
                    if damaged:
                        raise ValueError(f"Damaged ZIP member: {damaged}.")
                except (BadZipFile, OSError, ValueError) as error:
                    checks.append({"item": "Sample image archive structure", "status": "failed", "detail": str(error)})
                else:
                    checks.append({"item": "Sample image archive structure", "status": "verified", "detail": "ZIP members passed CRC checks."})

        ids = actual_labels = features = contract = None
        profile = None
        if dataset is not None and manifest is not None:
            try:
                contract, features, labels, ids = _features_and_labels(
                    metadata["task"], (dataset_meta["filename"], dataset), manifest
                )
                actual_labels = [float(value) if metadata["task"] == "regression" else str(_json_value(value)) for value in labels]
                if len(ids) != metadata["sample_count"] or len(features.columns) != metadata["feature_count"]:
                    raise ValueError("Dataset dimensions differ from saved project metadata.")
                profile = {"samples": len(ids), "features": len(features.columns), "task": metadata["task"]}
                if metadata["task"] == "classification":
                    profile["classes"] = [{"label": label, "count": count} for label, count in sorted(Counter(actual_labels).items())]
                else:
                    values = np.asarray(actual_labels, dtype=float)
                    if not np.isfinite(values).all():
                        raise ValueError("Regression targets contain non-finite values.")
                    profile["targets"] = {"minimum": float(values.min()), "median": float(np.median(values)),
                                          "maximum": float(values.max())}
            except (KeyError, TypeError, ValueError, UnicodeError) as error:
                checks.append({"item": "Dataset and manifest alignment", "status": "failed", "detail": str(error)})
                ids = actual_labels = None
            else:
                checks.append({"item": "Dataset and manifest alignment", "status": "verified",
                               "detail": f"{len(ids)} labelled rows and {len(features.columns)} feature columns match metadata."})

        for version in metadata.get("versions", []):
            number = version["number"]
            fingerprint = version.get("fingerprint", {})
            check_file(f"v{number}.joblib", f"V{number} model · {version['filename']}", fingerprint.get("sha256"))
            snapshot_name = f"v{number}_predictions.json"
            snapshot = check_file(snapshot_name, f"V{number} prediction file", None, record_unhashed=False)
            if snapshot is None:
                continue
            try:
                rows = json.loads(snapshot)["rows"]
                if not isinstance(rows, list) or not rows:
                    raise ValueError("Prediction rows are missing or empty.")
                if ids is None or actual_labels is None:
                    raise ValueError("Dataset could not be validated, so prediction alignment cannot be checked.")
                if len(rows) != len(ids) or any(
                    not isinstance(row, dict) or row.get("sample_id") != sample_id or not _saved_actual_matches(row.get("actual"), actual, metadata["task"]) or "prediction" not in row
                    for row, sample_id, actual in zip(rows, ids, actual_labels)
                ):
                    raise ValueError("Prediction rows are not aligned with the saved dataset.")
                expected_digest = version.get("prediction_sha256")
                digest = _prediction_digest(rows)
                if expected_digest and digest != expected_digest:
                    raise ValueError("Prediction content differs from the recorded SHA-256.")
                if metadata["task"] == "classification":
                    predicted_labels = [str(row["prediction"]) for row in rows]
                    computed_metrics = {
                        "accuracy": sum(predicted == actual for predicted, actual in zip(predicted_labels, actual_labels)) / len(rows),
                        "macro_f1": float(f1_score(actual_labels, predicted_labels, average="macro", zero_division=0)),
                    }
                else:
                    predicted = np.asarray([float(row["prediction"]) for row in rows], dtype=float)
                    if not np.isfinite(predicted).all():
                        raise ValueError("Regression predictions contain non-finite values.")
                    computed_metrics = _regression_metrics(np.asarray(actual_labels, dtype=float), predicted)
                if any(not np.isclose(actual_metric, version["metrics"][name], rtol=1e-8, atol=1e-10)
                       for name, actual_metric in computed_metrics.items()):
                    raise ValueError("Predictions do not reproduce the saved metrics.")
            except (KeyError, TypeError, ValueError, OverflowError, UnicodeError, json.JSONDecodeError) as error:
                checks.append({"item": f"V{number} prediction evidence", "status": "failed", "detail": str(error)})
            else:
                checks.append({"item": f"V{number} prediction evidence", "status": "verified" if expected_digest else "legacy",
                               "detail": "Rows, labels and saved metrics match; " +
                               ("recorded prediction SHA-256 matches." if expected_digest else "no creation-time prediction SHA-256 was saved.")})

        for version in metadata.get("versions", []):
            number = version["number"]
            rankings = version.get("explanations", {})
            digests = version.get("explanation_sha256", {})
            if rankings or digests:
                try:
                    if features is None or not isinstance(rankings, dict) or not isinstance(digests, dict):
                        raise ValueError("Dataset or explanation cache cannot be validated.")
                    selected = version.get("explanation_method", "auto")
                    methods = (("permutation",) if metadata["task"] == "regression" else
                               ("tree_shap", "lime") if selected == "auto" else (selected,))
                    if set(rankings) != set(methods) or set(digests) - set(methods):
                        raise ValueError("Saved explanation methods are incomplete or unexpected.")
                    digest_results = [_validate_tabular_explanation(
                        rankings[method], method,
                        [str(name) for name in features.columns[:50]] if method == "permutation" else
                        [str(name) for name in features.columns], digests.get(method)
                    ) for method in methods]
                    complete = all(digest_results)
                except (ValueError, TypeError) as error:
                    checks.append({"item": f"V{number} tabular explanations", "status": "failed", "detail": str(error)})
                else:
                    checks.append({"item": f"V{number} tabular explanations", "status": "verified" if complete else "legacy",
                                   "detail": "Feature rankings are aligned and finite; " +
                                   ("recorded SHA-256 matches." if complete else "older cache has no creation-time SHA-256.")})
            image_cache = version.get("image_explanations")
            image_digest = version.get("image_explanation_sha256")
            if image_cache is not None or image_digest is not None:
                try:
                    if ids is None or contract is None or not getattr(contract, "image_shape", None):
                        raise ValueError("Image dataset or manifest cannot be validated.")
                    count = len(image_cache.get("sample_ids", [])) if isinstance(image_cache, dict) else 0
                    if count not in {min(len(ids), 8), min(len(ids), 48)}:
                        raise ValueError("Image explanation cache has an unsupported sample count.")
                    expected_ids = [ids[index] for index in np.linspace(0, len(ids) - 1, count, dtype=int)]
                    complete = _validate_image_explanation(image_cache, expected_ids, image_digest)
                except (ValueError, TypeError, IndexError) as error:
                    checks.append({"item": f"V{number} image explanations", "status": "failed", "detail": str(error)})
                else:
                    checks.append({"item": f"V{number} image explanations", "status": "verified" if complete else "legacy",
                                   "detail": "Sample maps are aligned, bounded and finite; " +
                                   ("recorded SHA-256 matches." if complete else "older cache has no creation-time SHA-256.")})

        if (directory / "review_notes.json").is_file():
            try:
                if ids is None:
                    raise ValueError("Dataset could not be validated, so review sample IDs cannot be checked.")
                notes = self._validate_review_notes(self._read_review_notes(directory), set(ids), len(metadata["versions"]))
            except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
                checks.append({"item": "Human sample reviews", "status": "failed", "detail": str(error)})
            else:
                checks.append({"item": "Human sample reviews", "status": "verified",
                               "detail": f"{len(notes)} saved review records have valid fields and sample IDs; their authorship is not verified."})
        if (directory / "candidate_decisions.json").is_file():
            try:
                events = self._decision_events(directory, len(metadata["versions"]))
            except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
                checks.append({"item": "Human candidate decisions", "status": "failed", "detail": str(error)})
            else:
                checks.append({"item": "Human candidate decisions", "status": "verified",
                               "detail": f"{len(events)} saved decisions have valid fields and version references; their authorship is not verified."})

        failed = sum(item["status"] == "failed" for item in checks)
        legacy = sum(item["status"] == "legacy" for item in checks)
        return {"project_id": project_id, "project_name": metadata["name"], "checked_at": _now(),
                "status": "failed" if failed else "limited" if legacy else "verified",
                "failed_count": failed, "legacy_count": legacy, "checks": checks, "dataset_profile": profile,
                "note": "This checks saved bytes, alignment, metrics and mutable review record structure without executing models. It cannot prove authorship or artifact origin, or detect coordinated edits to both files and metadata."}

    def explanation_timeline(self, project_id: str, *, refresh: bool = False) -> dict:
        """Cache bounded tabular explanation rankings for saved versions on demand."""
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            dataset = (metadata["dataset"]["filename"], (directory / "dataset.csv").read_bytes())
            contract, features, labels, _ = _features_and_labels(
                metadata["task"], dataset, (directory / "manifest.json").read_bytes()
            )
            if getattr(contract, "image_column", None) or getattr(contract, "image_shape", None):
                if metadata["task"] == "classification" and getattr(contract, "image_shape", None):
                    return self._image_explanation_timeline(directory, metadata, contract, features, labels, refresh=refresh)
                return {"project": metadata, "available": False,
                        "reason": "Image explanations require a classification manifest with image_shape."}
            changed = False
            regression = metadata["task"] == "regression"
            methods = ("permutation",) if regression else ("tree_shap", "lime")
            for version in metadata["versions"]:
                selected_method = version.get("explanation_method", "auto")
                requested = ("permutation",) if regression else methods if selected_method == "auto" else (selected_method,)
                rankings = version.get("explanations", {})
                digests = version.get("explanation_sha256", {})
                if not refresh and (rankings or digests):
                    if not isinstance(rankings, dict) or not isinstance(digests, dict) or set(rankings) != set(requested) or set(digests) - set(requested):
                        raise ValueError(f"V{version['number']} explanation cache is incomplete. Recompute saved explanations to repair it.")
                    try:
                        for method in requested:
                            _validate_tabular_explanation(
                                rankings[method], method,
                                [str(name) for name in features.columns[:50]] if method == "permutation" else
                                [str(name) for name in features.columns], digests.get(method)
                            )
                    except (ValueError, TypeError) as error:
                        raise ValueError(f"V{version['number']} {error} Recompute saved explanations to repair it.") from error
                    continue
                number = version["number"]
                filename = version["filename"]
                model = load_uploaded_model((directory / f"v{number}.joblib").read_bytes(), filename)
                validate_model_features(model, features)
                if regression:
                    summaries = {"permutation": _regression_permutation_summary(model, features, labels)}
                else:
                    summaries = {}
                    if "tree_shap" in requested:
                        summaries["tree_shap"] = _tabular_shap_summary(model, features.iloc[:50])
                    if "lime" in requested:
                        summaries["lime"] = _tabular_lime_summary(model, features, max_rows=8)
                version["explanations"] = summaries
                version["explanation_sha256"] = {method: _explanation_digest(summary) for method, summary in summaries.items()}
                changed = True
            if changed:
                self._write(directory / "project.json", metadata)
            baseline = metadata["versions"][int(metadata.get("baseline_version", 1)) - 1]
            comparisons = {}
            metric_name = "mae" if regression else "accuracy"
            for method in methods:
                comparisons[method] = [
                    {"version": version["number"],
                     f"{metric_name}_change": version["metrics"][metric_name] - baseline["metrics"][metric_name],
                     **_compare_explanation_rankings(
                         baseline.get("explanations", {}).get(method, {"available": False, "features": []}),
                         version.get("explanations", {}).get(method, {"available": False, "features": []})
                     )}
                    for version in metadata["versions"]
                ]
            return {"project": metadata, "available": True,
                    "methods": list(methods),
                    "baseline_version": baseline["number"], "comparisons": comparisons,
                    "note": ("Permutation importance uses up to 64 fixed rows, the first 50 features, and 3 deterministic shuffles per feature for every version. Values are MAE increases after shuffling; compare rankings and inspect the MAE change against the saved baseline."
                             if regression else "Each version uses its upload-time explanation choice. Auto calculates both available methods. Tree SHAP uses up to 50 rows; LIME uses up to 8 rows with deterministic sampling. Compare rankings within one method, not raw values across methods.")}

    def explanation_review(self, project_id: str, reference: int, target: int, method: str) -> dict:
        """Compare two saved tabular explanations and all versions against the reference."""
        timeline = self.explanation_timeline(project_id)
        if not timeline.get("available") or timeline.get("kind") == "image":
            raise ValueError("Version feature review requires a tabular project.")
        versions = timeline["project"]["versions"]
        if method not in timeline["methods"]:
            raise ValueError("Choose an available explanation method.")
        if reference < 1 or target < 1 or reference > len(versions) or target > len(versions) or reference == target:
            raise ValueError("Choose two different saved versions in this project.")
        first, second = versions[reference - 1], versions[target - 1]
        first_summary = first["explanations"][method]
        second_summary = second["explanations"][method]
        comparison = _compare_explanation_rankings(first_summary, second_summary)
        metric_name = "mae" if timeline["project"]["task"] == "regression" else "accuracy"
        metric_change = float(second["metrics"][metric_name] - first["metrics"][metric_name])
        trend = []
        for version in versions:
            trend.append({
                "version": version["number"], "filename": version["filename"],
                f"{metric_name}_change": float(version["metrics"][metric_name] - first["metrics"][metric_name]),
                **_compare_explanation_rankings(first_summary, version["explanations"][method]),
            })
        movements = []
        entered, left = [], []
        if comparison["available"]:
            first_features = first_summary["features"]
            second_features = second_summary["features"]
            first_values = {item["feature"]: float(item["importance"]) for item in first_features}
            second_values = {item["feature"]: float(item["importance"]) for item in second_features}
            names = sorted(first_values)
            first_ranks = dict(zip(names, (float(rank) for rank in rankdata([-first_values[name] for name in names], method="average"))))
            second_ranks = dict(zip(names, (float(rank) for rank in rankdata([-second_values[name] for name in names], method="average"))))
            first_top = {item["feature"] for item in first_features if float(item["importance"]) > 0}
            second_top = {item["feature"] for item in second_features if float(item["importance"]) > 0}
            first_top = set(sorted(first_top, key=lambda name: (-first_values[name], name))[:5])
            second_top = set(sorted(second_top, key=lambda name: (-second_values[name], name))[:5])
            entered = sorted(second_top - first_top, key=lambda name: second_ranks[name])
            left = sorted(first_top - second_top, key=lambda name: first_ranks[name])
            movements = [{
                "feature": name, "reference_rank": first_ranks[name], "target_rank": second_ranks[name],
                "rank_gain": first_ranks[name] - second_ranks[name],
                "reference_importance": first_values[name], "target_importance": second_values[name],
            } for name in first_ranks]
            movements.sort(key=lambda item: (-abs(item["rank_gain"]), item["target_rank"], item["feature"]))
        return {
            "reference_version": reference, "target_version": target, "reference_name": first["filename"],
            "target_name": second["filename"], "method": method, "metric": metric_name,
            "metric_change": metric_change, "comparison": comparison, "trend": trend,
            "feature_movements": movements, "entered_top_five": entered, "left_top_five": left,
            "note": "Rank gain is reference rank minus target rank; positive values move toward rank 1. Tied importance values share their average rank. "
                    "Rank association and top-five overlap are descriptive, not significance tests.",
        }

    def _image_explanation_timeline(self, directory: Path, metadata: dict, contract,
                                    features, labels, *, refresh: bool = False) -> dict:
        """Cache a bounded, fixed image audit for each saved classification model."""
        count = min(len(features), 48)
        indices = np.linspace(0, len(features) - 1, count, dtype=int)
        selected = features.iloc[indices]
        saved_rows = []
        all_prediction_rows = []
        for version in metadata["versions"]:
            rows = json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"]
            if len(rows) != len(features) or any(str(row["actual"]) != str(_json_value(label)) for row, label in zip(rows, labels)):
                raise ValueError("Saved image predictions are not aligned to the project dataset.")
            all_prediction_rows.append(rows)
            saved_rows.append([rows[index] for index in indices])
        sample_ids = [row["sample_id"] for row in saved_rows[0]]
        if any([row["sample_id"] for row in rows] != sample_ids for rows in saved_rows):
            raise ValueError("Saved image predictions are not aligned across versions.")

        changed = False
        for version, rows in zip(metadata["versions"], saved_rows):
            cached = version.get("image_explanations")
            needs_display_map = max(contract.image_shape[:2]) > 8
            if cached is not None and not refresh and cached.get("sample_ids") == sample_ids and (not needs_display_map or cached.get("display_maps")):
                try:
                    _validate_image_explanation(cached, sample_ids, version.get("image_explanation_sha256"))
                except (ValueError, TypeError) as error:
                    raise ValueError(f"V{version['number']} {error} Recompute saved explanations to repair it.") from error
                continue
            model = load_uploaded_model((directory / f"v{version['number']}.joblib").read_bytes(), version["filename"])
            validate_model_features(model, selected)
            predictions = np.asarray(model.predict(selected))
            if predictions.shape != (count,) or any(str(_json_value(value)) != str(row["prediction"]) for value, row in zip(predictions, rows)):
                raise ValueError("Saved image predictions do not match the stored model.")
            maps, info = _model_explanations(model, selected, predictions, contract.image_shape, contract.explanation_method)
            compact = [_small_image_map(value) for value in maps[:count]]
            compact.extend([None] * (count - len(compact)))
            display_maps = [_display_image_map(value) for value in maps[:count]]
            display_maps.extend([None] * (count - len(display_maps)))
            version["image_explanations"] = {
                "sample_ids": sample_ids, "method": info["method"], "label": info["label"],
                "note": info["note"], "maps": compact, "display_maps": display_maps,
            }
            version["image_explanation_sha256"] = _explanation_digest(version["image_explanations"])
            changed = True
        if changed:
            self._write(directory / "project.json", metadata)

        baseline_number = int(metadata.get("baseline_version", 1))
        baseline = metadata["versions"][baseline_number - 1]
        baseline_rows = saved_rows[baseline_number - 1]
        comparisons = []
        for version, rows, all_rows in zip(metadata["versions"], saved_rows, all_prediction_rows):
            first = baseline["image_explanations"]
            second = version["image_explanations"]
            compatible = first["method"] == second["method"] and first["method"] != "unavailable"
            similarities = [
                _explanation_similarity(first["maps"][index], second["maps"][index])
                if compatible and str(old["prediction"]) == str(new["prediction"]) else None
                for index, (old, new) in enumerate(zip(baseline_rows, rows))
            ]
            valid = [value for value in similarities if value is not None]
            comparisons.append({"version": version["number"], "method": second["method"],
                                "same_prediction": sum(str(old["prediction"]) == str(new["prediction"]) for old, new in zip(baseline_rows, rows)),
                                "full_prediction_agreement": sum(str(old["prediction"]) == str(new["prediction"])
                                                                 for old, new in zip(all_prediction_rows[baseline_number - 1], all_rows)),
                                "full_prediction_count": len(all_rows),
                                "comparable": len(valid), "mean_similarity": float(np.mean(valid)) if valid else None,
                                "similarities": similarities,
                                "reason": None if compatible else "Explanation methods differ or are unavailable; map similarity is not comparable."})
        return {"project": metadata, "kind": "image", "available": True,
                "baseline_version": baseline_number, "sample_ids": sample_ids,
                "samples": [{"sample_id": sample_id, "actual": str(saved_rows[0][index]["actual"]),
                             "predictions": [str(rows[index]["prediction"]) for rows in saved_rows]}
                            for index, sample_id in enumerate(sample_ids)],
                "comparisons": comparisons,
                "has_images": (directory / "images.zip").is_file() and bool(getattr(contract, "image_column", None)),
                "note": f"Prediction agreement uses all {len(features)} labelled rows. Explanation maps use {count} fixed, evenly spaced samples across every saved version. Display maps retain up to 32×32 spatial cells; similarity uses compact 8×8 maps only where predictions and explanation methods agree and both maps have nonzero activation. The audit is descriptive and has no automatic drift threshold."}

    def export_project(self, project_id: str) -> bytes:
        """Pack one complete project for transfer to another local installation."""
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            names = ["project.json", "dataset.csv", "manifest.json"]
            if (directory / "review_notes.json").is_file():
                names.append("review_notes.json")
            if (directory / "candidate_decisions.json").is_file():
                names.append("candidate_decisions.json")
            if (directory / "images.zip").is_file():
                names.append("images.zip")
            for version in metadata["versions"]:
                number = version["number"]
                names.extend([f"v{number}.joblib", f"v{number}_predictions.json"])
            if sum((directory / name).stat().st_size for name in names) > MAX_PROJECT_ARCHIVE_BYTES:
                raise ValueError("Project backup exceeds the 200 MB local limit.")
            output = BytesIO()
            with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
                for name in names:
                    archive.write(directory / name, name)
            return output.getvalue()

    def import_project(self, payload: bytes) -> dict:
        """Validate a project archive without loading its serialized models."""
        try:
            with ZipFile(BytesIO(payload)) as archive:
                entries = archive.infolist()
                names = [entry.filename for entry in entries]
                if len(names) != len(set(names)) or any("/" in name or "\\" in name or name.startswith(".") for name in names):
                    raise ValueError("Project archive contains invalid or duplicate paths.")
                if sum(entry.file_size for entry in entries) > MAX_PROJECT_ARCHIVE_BYTES:
                    raise ValueError("Project archive expands beyond the 200 MB local limit.")
                if "project.json" not in names:
                    raise ValueError("Project archive is missing project.json.")
                metadata = json.loads(archive.read("project.json"))
                if not isinstance(metadata, dict) or metadata.get("task") not in {"classification", "regression"}:
                    raise ValueError("Project archive has invalid metadata.")
                if type(metadata.get("archived", False)) is not bool or not isinstance(metadata.get("name"), str):
                    raise ValueError("Project archive has invalid lifecycle metadata.")
                versions = metadata.get("versions")
                if not isinstance(versions, list) or not versions or len(versions) > 1000:
                    raise ValueError("Project archive has invalid versions.")
                expected = {"project.json", "dataset.csv", "manifest.json"}
                if "review_notes.json" in names:
                    expected.add("review_notes.json")
                if "candidate_decisions.json" in names:
                    expected.add("candidate_decisions.json")
                if "images.zip" in names:
                    expected.add("images.zip")
                for index, version in enumerate(versions, start=1):
                    if not isinstance(version, dict) or version.get("number") != index:
                        raise ValueError("Project archive has an invalid version order.")
                    expected.update({f"v{index}.joblib", f"v{index}_predictions.json"})
                if set(names) != expected:
                    raise ValueError("Project archive has missing or unexpected files.")
                dataset = archive.read("dataset.csv")
                if artifact_fingerprint(metadata["dataset"]["filename"], dataset) != metadata["dataset"]:
                    raise ValueError("Project dataset fingerprint does not match its metadata.")
                manifest = archive.read("manifest.json")
                if metadata.get("manifest_sha256") and hashlib.sha256(manifest).hexdigest() != metadata["manifest_sha256"]:
                    raise ValueError("Project manifest SHA-256 does not match its metadata.")
                contract, features, labels, ids = _features_and_labels(metadata["task"], (metadata["dataset"]["filename"], dataset), manifest)
                if len(ids) != metadata.get("sample_count"):
                    raise ValueError("Project sample count does not match its dataset.")
                actual = [float(value) if metadata["task"] == "regression" else str(_json_value(value)) for value in labels]
                if "review_notes.json" in names:
                    review_payload = archive.read("review_notes.json")
                    if len(review_payload) > MAX_REVIEW_FILE_BYTES:
                        raise ValueError("Project review notes exceed the 8 MB limit.")
                    self._validate_review_notes(json.loads(review_payload), set(ids), len(versions))
                if "candidate_decisions.json" in names:
                    decision_payload = archive.read("candidate_decisions.json")
                    if len(decision_payload) > MAX_DECISION_FILE_BYTES:
                        raise ValueError("Project decisions exceed the 1 MB limit.")
                    self._validate_decisions(json.loads(decision_payload), len(versions))
                for index, version in enumerate(versions, start=1):
                    model = archive.read(f"v{index}.joblib")
                    if artifact_fingerprint(version["fingerprint"]["filename"], model) != version["fingerprint"]:
                        raise ValueError(f"V{index} model fingerprint does not match its metadata.")
                    rows = json.loads(archive.read(f"v{index}_predictions.json"))["rows"]
                    if not isinstance(rows, list) or len(rows) != len(ids) or any(
                        not isinstance(row, dict) or row.get("sample_id") != sample_id or not _saved_actual_matches(row.get("actual"), label, metadata["task"]) or "prediction" not in row
                        for row, sample_id, label in zip(rows, ids, actual)
                    ):
                        raise ValueError(f"V{index} predictions are not aligned to the dataset.")
                    if version.get("prediction_sha256") and _prediction_digest(rows) != version["prediction_sha256"]:
                        raise ValueError(f"V{index} prediction SHA-256 does not match its metadata.")
                    rankings = version.get("explanations", {})
                    digests = version.get("explanation_sha256", {})
                    if rankings or digests:
                        selected = version.get("explanation_method", "auto")
                        methods = (("permutation",) if metadata["task"] == "regression" else
                                   ("tree_shap", "lime") if selected == "auto" else (selected,))
                        if not isinstance(rankings, dict) or not isinstance(digests, dict) or set(rankings) != set(methods) or set(digests) - set(methods):
                            raise ValueError(f"V{index} explanation cache is incomplete.")
                        for method in methods:
                            _validate_tabular_explanation(
                                rankings[method], method,
                                [str(name) for name in features.columns[:50]] if method == "permutation" else
                                [str(name) for name in features.columns], digests.get(method)
                            )
                    if version.get("image_explanations") is not None or version.get("image_explanation_sha256") is not None:
                        if not getattr(contract, "image_shape", None):
                            raise ValueError(f"V{index} has image explanations without an image manifest.")
                        image_cache = version.get("image_explanations")
                        count = len(image_cache.get("sample_ids", [])) if isinstance(image_cache, dict) else 0
                        if count not in {min(len(ids), 8), min(len(ids), 48)}:
                            raise ValueError(f"V{index} image explanation cache has an unsupported sample count.")
                        expected_ids = [ids[position] for position in np.linspace(0, len(ids) - 1, count, dtype=int)]
                        _validate_image_explanation(version.get("image_explanations"), expected_ids,
                                                    version.get("image_explanation_sha256"))
                if "images.zip" in names:
                    if metadata.get("images_sha256") and hashlib.sha256(archive.read("images.zip")).hexdigest() != metadata["images_sha256"]:
                        raise ValueError("Project image archive SHA-256 does not match its metadata.")
                    load_uploaded_images(archive.read("images.zip"), "images.zip")
                elif metadata.get("images_sha256"):
                    raise ValueError("Project image archive is missing.")
                restored = {**metadata, "id": uuid4().hex, "name": _safe_name(metadata["name"])}
                with self._lock:
                    with TemporaryDirectory(dir=self.root) as temporary:
                        directory = Path(temporary)
                        for name in expected - {"project.json"}:
                            (directory / name).write_bytes(archive.read(name))
                        self._write(directory / "project.json", restored)
                        directory.rename(self.root / restored["id"])
                return restored
        except (BadZipFile, KeyError, TypeError, OverflowError, json.JSONDecodeError) as error:
            raise ValueError("Project archive is invalid or incomplete.") from error

    def set_baseline(self, project_id: str, version: int) -> dict:
        """Remember an earlier reference version independently for each project."""
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            if type(version) is not int or not 1 <= version < len(metadata["versions"]):
                raise ValueError("Choose a saved baseline earlier than the latest version.")
            updated = {**metadata, "baseline_version": version}
            self._write(directory / "project.json", updated)
            return updated

    def set_version_note(self, project_id: str, version: int, note: str) -> dict:
        """Save a short human description without changing the model snapshot."""
        if not isinstance(note, str):
            raise ValueError("Version note must be text.")
        note = note.strip()
        if len(note) > 240 or any(ord(char) < 32 for char in note):
            raise ValueError("Version note must contain at most 240 printable characters.")
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            if type(version) is not int or not 1 <= version <= len(metadata["versions"]):
                raise ValueError("Choose a saved version for the note.")
            versions = [*metadata["versions"]]
            versions[version - 1] = {**versions[version - 1], "note": note}
            updated = {**metadata, "versions": versions}
            self._write(directory / "project.json", updated)
            return updated

    @staticmethod
    def _validate_review_notes(notes: object, sample_ids: set[str], version_count: int) -> dict:
        if not isinstance(notes, dict) or len(notes) > MAX_REVIEW_NOTES:
            raise ValueError("Project review notes have an invalid format or count.")
        for sample_id, entry in notes.items():
            if sample_id not in sample_ids or not isinstance(entry, dict):
                raise ValueError("Project review notes reference an invalid sample.")
            status, note, updated_at = entry.get("status"), entry.get("note"), entry.get("updated_at")
            if not isinstance(status, str) or status not in REVIEW_STATUSES or not isinstance(note, str) or len(note) > 500 or not isinstance(updated_at, str) or len(updated_at) > 64:
                raise ValueError("Project review note has invalid fields.")
            if any(ord(char) < 32 and char not in "\n\t" for char in note):
                raise ValueError("Project review note has invalid characters.")
            if "reviewed_version" in entry or "reviewed_prediction" in entry:
                version, prediction = entry.get("reviewed_version"), entry.get("reviewed_prediction")
                if (type(version) is not int or not 1 <= version <= version_count
                        or not isinstance(prediction, (str, int, float, bool))
                        or isinstance(prediction, float) and not np.isfinite(prediction)):
                    raise ValueError("Project review note has an invalid prediction snapshot.")
        return notes

    @staticmethod
    def _review_freshness(entry: dict, latest_version: int, latest_prediction: object) -> dict:
        reviewed_version = entry.get("reviewed_version")
        freshness = "unknown" if reviewed_version is None else (
            "changed" if entry["reviewed_prediction"] != latest_prediction else "unchanged")
        return {**entry, "latest_version": latest_version, "latest_prediction": latest_prediction,
                "freshness": freshness, "changed_since_review": freshness == "changed"}

    def _read_review_notes(self, directory: Path) -> dict:
        path = directory / "review_notes.json"
        if not path.is_file():
            return {}
        if path.stat().st_size > MAX_REVIEW_FILE_BYTES:
            raise ValueError("Project review notes exceed the 8 MB limit.")
        return json.loads(path.read_text(encoding="utf-8"))

    def set_sample_review(self, project_id: str, sample_id: str, status: str, note: str) -> dict:
        """Persist one human review decision without changing model predictions."""
        if not isinstance(sample_id, str) or not sample_id or len(sample_id) > 1024:
            raise ValueError("Choose a valid sample ID.")
        if status not in REVIEW_STATUSES:
            raise ValueError("Choose a valid review status.")
        if not isinstance(note, str) or len(note) > 500 or any(ord(char) < 32 and char not in "\n\t" for char in note):
            raise ValueError("Review note must contain at most 500 printable characters.")
        note = note.strip()
        with self._lock:
            directory = self._directory(project_id)
            first = json.loads((directory / "v1_predictions.json").read_text(encoding="utf-8"))["rows"]
            if sample_id not in {item["sample_id"] for item in first}:
                raise ValueError("Sample ID was not found in this project.")
            notes = self._read_review_notes(directory)
            metadata = self._read(directory)
            self._validate_review_notes(notes, {item["sample_id"] for item in first}, len(metadata["versions"]))
            if status == "unreviewed" and not note:
                notes.pop(sample_id, None)
                entry = None
            else:
                version = len(metadata["versions"])
                latest = json.loads((directory / f"v{version}_predictions.json").read_text(encoding="utf-8"))["rows"]
                prediction = next(item["prediction"] for item in latest if item["sample_id"] == sample_id)
                notes[sample_id] = {"status": status, "note": note, "updated_at": _now(),
                                    "reviewed_version": version, "reviewed_prediction": prediction}
                entry = notes[sample_id]
            if len(notes) > MAX_REVIEW_NOTES:
                raise ValueError("Project review notes exceed the 10,000-sample limit.")
            if len(json.dumps(notes, ensure_ascii=False).encode("utf-8")) > MAX_REVIEW_FILE_BYTES:
                raise ValueError("Project review notes exceed the 8 MB limit.")
            self._write(directory / "review_notes.json", notes)
            return {"sample_id": sample_id, "review": self._review_freshness(entry, len(metadata["versions"]), entry["reviewed_prediction"]) if entry else None}

    def sample_reviews(self, project_id: str, *, status: str | None = None, search: str = "", changed: bool = False,
                       offset: int = 0, limit: int | None = 50) -> dict:
        if status is not None and status not in REVIEW_STATUSES:
            raise ValueError("Unknown review status filter.")
        if type(changed) is not bool:
            raise ValueError("Changed-since-review filter must be a boolean.")
        if not isinstance(search, str) or len(search) > 100 or offset < 0 or (limit is not None and not 1 <= limit <= 100):
            raise ValueError("Review search or page size is invalid.")
        directory = self._directory(project_id)
        metadata = self._read(directory)
        notes = self._read_review_notes(directory)
        latest = json.loads((directory / f"v{len(metadata['versions'])}_predictions.json").read_text(encoding="utf-8"))["rows"]
        indexed = {item["sample_id"]: item for item in latest}
        self._validate_review_notes(notes, set(indexed), len(metadata["versions"]))
        counts = {value: 0 for value in REVIEW_STATUSES}
        counts["unreviewed"] = metadata["sample_count"] - len(notes)
        for entry in notes.values():
            counts[entry["status"]] += 1
        rows = [{"sample_id": sample_id,
                 **self._review_freshness(entry, len(metadata["versions"]), indexed[sample_id]["prediction"]),
                 "actual": indexed[sample_id]["actual"]} for sample_id, entry in notes.items()]
        changed_count = sum(item["changed_since_review"] for item in rows)
        matches = [item for item in rows if (status is None or item["status"] == status)
                   and (not changed or item["changed_since_review"])
                   and (not search or search.casefold() in item["sample_id"].casefold() or search.casefold() in item["note"].casefold())]
        matches.sort(key=lambda item: (item["updated_at"], item["sample_id"]), reverse=True)
        shown = matches[offset:offset + limit] if limit is not None else matches[offset:]
        if (directory / "images.zip").is_file():
            image_names = self._sample_image_names(project_id)
            for item in shown:
                item["has_image"] = item["sample_id"] in image_names
        return {"project_id": project_id, "counts": counts, "changed_count": changed_count, "total": len(matches), "offset": offset,
                "limit": limit, "has_more": offset + len(shown) < len(matches),
                "has_images": (directory / "images.zip").is_file(), "reviews": shown}

    def export_sample_reviews_csv(self, project_id: str, *, status: str | None = None,
                                  search: str = "", changed: bool = False) -> bytes:
        result = self.sample_reviews(project_id, status=status, search=search, changed=changed, limit=None)
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["sample_id", "status", "note", "updated_at", "actual", "reviewed_version", "reviewed_prediction", "latest_version", "latest_prediction", "freshness"])
        for item in result["reviews"]:
            writer.writerow([_safe_csv_cell(item[key]) if item.get(key) is not None else "" for key in
                             ("sample_id", "status", "note", "updated_at", "actual", "reviewed_version", "reviewed_prediction", "latest_version", "latest_prediction", "freshness")])
        return output.getvalue().encode("utf-8-sig")

    def _sample_image_names(self, project_id: str) -> dict[str, str]:
        directory = self._directory(project_id)
        metadata = self._read(directory)
        if metadata["task"] != "classification" or not (directory / "images.zip").is_file():
            raise ValueError("This project has no sample images.")
        manifest = (directory / "manifest.json").read_bytes()
        contract = parse_manifest(manifest)
        if not contract.image_column:
            raise ValueError("This project has no sample images.")
        image_names = self._image_names.get(project_id)
        if image_names is None:
            dataset = (metadata["dataset"]["filename"], (directory / "dataset.csv").read_bytes())
            frame = load_uploaded_dataset(dataset[1], dataset[0])
            rows = json.loads((directory / "v1_predictions.json").read_text(encoding="utf-8"))["rows"]
            if len(frame) != len(rows):
                raise ValueError("Saved sample images are not aligned to the project dataset.")
            image_names = {
                str(row["sample_id"]): str(name)
                for row, name in zip(rows, frame[contract.image_column])
                if str(name).strip() and str(name).lower() != "nan"
            }
            self._image_names[project_id] = image_names
        return image_names

    def get_sample_image(self, project_id: str, sample_id: str) -> tuple[str, bytes]:
        """Return one saved display image without extracting the archive."""
        directory = self._directory(project_id)
        image_names = self._sample_image_names(project_id)
        filename = image_names.get(sample_id)
        if filename is None:
            raise ValueError("Sample not found in this project.")
        path = PurePosixPath(filename)
        if path.is_absolute() or ".." in path.parts or filename != path.as_posix():
            raise ValueError("Invalid sample image path.")
        media_type = IMAGE_MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise ValueError("Unsupported sample image type.")
        try:
            with ZipFile(directory / "images.zip") as archive:
                entry = archive.getinfo(filename)
                if entry.file_size > MAX_IMAGE_BYTES:
                    raise ValueError("Sample image exceeds the 2 MB limit.")
                content = archive.read(entry)
        except (BadZipFile, KeyError) as error:
            raise ValueError("Sample image is missing from the archive.") from error
        return media_type, content

    def create_project(self, *, name: str, task: str, dataset: tuple[str, bytes], manifest: bytes, model: tuple[str, bytes], images: tuple[str, bytes] | None = None, history_models: list[tuple[str, bytes]] | None = None, explanation_method: str = "auto") -> dict:
        name = _safe_name(name)
        explanation_method = _selected_explanation_method(explanation_method)
        if task not in {"classification", "regression"}:
            raise ValueError("Task must be classification or regression.")
        if task == "regression" and images:
            raise ValueError("Image ZIP is only supported for classification projects.")
        contract, features, labels, ids = _features_and_labels(task, dataset, manifest)
        data_kind = "image" if getattr(contract, "image_shape", None) or getattr(contract, "image_column", None) else "tabular"
        if task != "classification" or data_kind == "image":
            explanation_method = "auto"
        if task == "classification" and getattr(contract, "image_column", None) and not images:
            raise ValueError("Upload an image ZIP when manifest image_column is set.")
        if images:
            if not getattr(contract, "image_column", None):
                raise ValueError("Manifest requires image_column when an image ZIP is uploaded.")
            available_images = load_uploaded_images(images[1], images[0])
            frame = load_uploaded_dataset(dataset[1], dataset[0])
            missing = [str(name) for name in frame[contract.image_column] if str(name).strip() and str(name).lower() != "nan" and str(name) not in available_images]
            if missing:
                raise ValueError(f"Image archive is missing a CSV-referenced image: {missing[0]}.")
        models = [model, *(history_models or [])]
        # Evaluate every model before creating the project, so a bad historical
        # model never leaves behind a partial timeline.
        scores = [_score(task, item, features, labels, ids) for item in models]
        project_id = uuid4().hex
        created = _now()
        versions = [
            {"number": number, "filename": item[0], "created_at": created, "fingerprint": artifact_fingerprint(*item), "metrics": score["metrics"], "class_metrics": score["class_metrics"], "explanation_method": explanation_method,
             "prediction_sha256": _prediction_digest(score["predictions"])}
            for number, (item, score) in enumerate(zip(models, scores), start=1)
        ]
        metadata = {"id": project_id, "name": name, "task": task, "created_at": created, "dataset": artifact_fingerprint(*dataset), "data_kind": data_kind,
                    "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                    "images_sha256": hashlib.sha256(images[1]).hexdigest() if images else None,
                    "sample_count": len(ids), "feature_count": len(features.columns), "baseline_version": 1, "versions": versions}
        with self._lock:
            with TemporaryDirectory(dir=self.root) as temporary:
                path = Path(temporary)
                (path / "dataset.csv").write_bytes(dataset[1])
                (path / "manifest.json").write_bytes(manifest)
                if images:
                    (path / "images.zip").write_bytes(images[1])
                for number, (item, score) in enumerate(zip(models, scores), start=1):
                    (path / f"v{number}.joblib").write_bytes(item[1])
                    self._write(path / f"v{number}_predictions.json", {"rows": score["predictions"]})
                self._write(path / "project.json", metadata)
                path.rename(self.root / project_id)
        return metadata

    def add_version(self, project_id: str, model: tuple[str, bytes]) -> dict:
        """Keep the single-model API available for existing callers."""
        return self.add_versions(project_id, [model])

    def add_versions(self, project_id: str, models: list[tuple[str, bytes]], explanation_method: str = "auto") -> dict:
        """Evaluate and append an ordered batch against the fixed project data."""
        if not models:
            raise ValueError("Upload at least one model for the new versions.")
        explanation_method = _selected_explanation_method(explanation_method)
        with self._lock:
            directory = self._directory(project_id)
            metadata = self._read(directory)
            if metadata.get("archived", False):
                raise ValueError("Restore this archived project before uploading new versions.")
            dataset = (metadata["dataset"]["filename"], (directory / "dataset.csv").read_bytes())
            manifest = (directory / "manifest.json").read_bytes()
            contract, features, labels, ids = _features_and_labels(metadata["task"], dataset, manifest)
            if metadata["task"] != "classification" or getattr(contract, "image_shape", None) or getattr(contract, "image_column", None):
                explanation_method = "auto"
            # Check every model before publishing any new version.
            scores = [_score(metadata["task"], model, features, labels, ids) for model in models]
            first_number = len(metadata["versions"]) + 1
            created = _now()
            versions = [
                {"number": number, "filename": model[0], "created_at": created, "fingerprint": artifact_fingerprint(*model), "metrics": scored["metrics"], "class_metrics": scored["class_metrics"], "explanation_method": explanation_method,
                 "prediction_sha256": _prediction_digest(scored["predictions"])}
                for number, (model, scored) in enumerate(zip(models, scores), start=first_number)
            ]
            updated = {**metadata, "versions": [*metadata["versions"], *versions]}
            written = []
            try:
                with TemporaryDirectory(dir=directory) as temporary:
                    staging = Path(temporary)
                    for version, model, scored in zip(versions, models, scores):
                        number = version["number"]
                        (staging / f"v{number}.joblib").write_bytes(model[1])
                        self._write(staging / f"v{number}_predictions.json", {"rows": scored["predictions"]})
                    for item in staging.iterdir():
                        destination = directory / item.name
                        item.replace(destination)
                        written.append(destination)
                    self._write(directory / "project.json", updated)
            except Exception:
                for path in written:
                    path.unlink(missing_ok=True)
                raise
            return updated

    def compare(self, project_id: str, target: int | None = None) -> dict:
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if not versions:
            raise ValueError("Project has no versions.")
        if target is None:
            target = len(versions)
        if target < 1 or target > len(versions):
            raise ValueError("Version not found.")
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"] for version in versions]
        reference = records[target - 1]
        class_trends: dict[str, list[dict]] = {}
        sample_changes = []
        persistent_failures = []
        persistent_failure_total = 0
        for i, row in enumerate(reference):
            actual = row["actual"]
            predictions = [record[i]["prediction"] for record in records]
            if any(record[i]["sample_id"] != row["sample_id"] or record[i]["actual"] != actual for record in records):
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
            if metadata["task"] == "classification":
                correct = [prediction == actual for prediction in predictions]
                if not any(correct):
                    persistent_failure_total += 1
                    if len(persistent_failures) < 30:
                        persistent_failures.append({"sample_id": row["sample_id"], "actual": actual, "predictions": predictions})
                if len(set(correct)) > 1 or len(set(predictions)) > 1:
                    sample_changes.append({"sample_id": row["sample_id"], "actual": actual, "predictions": predictions, "correct": correct})
            else:
                errors = [abs(prediction - actual) for prediction in predictions]
                sample_changes.append({"sample_id": row["sample_id"], "actual": actual, "predictions": predictions, "absolute_errors": errors, "change_from_first": errors[target - 1] - errors[0]})
        if metadata["task"] == "classification":
            for version in versions:
                for item in version["class_metrics"]:
                    class_trends.setdefault(item["label"], []).append({"version": version["number"], "accuracy": item["accuracy"], "count": item["count"]})
            comparisons = []
            for version, earlier in zip(versions, records):
                if version["number"] == target:
                    continue
                improved = sum(old["prediction"] != old["actual"] and new["prediction"] == new["actual"] for old, new in zip(earlier, reference))
                regressed = sum(old["prediction"] == old["actual"] and new["prediction"] != new["actual"] for old, new in zip(earlier, reference))
                comparisons.append({"against_version": version["number"], "improved": improved, "regressed": regressed,
                                    "accuracy_change": versions[target - 1]["metrics"]["accuracy"] - version["metrics"]["accuracy"],
                                    "mcnemar_p": _exact_mcnemar_p(regressed, improved)})
            for entry, adjusted in zip(comparisons, _holm_p_values([entry["mcnemar_p"] for entry in comparisons])):
                entry["holm_p"] = adjusted
            persistent_weak_classes = [label for label, points in class_trends.items() if all(point["accuracy"] < 0.8 for point in points)]
            baseline_number = int(metadata.get("baseline_version", 1))
            review_queue = _review_rows(records, baseline_number, target)[0] if baseline_number < target else None
        else:
            sample_changes.sort(key=lambda item: abs(item["change_from_first"]), reverse=True)
            comparisons = [{"against_version": version["number"], "mae_change": versions[target - 1]["metrics"]["mae"] - version["metrics"]["mae"]} for version in versions if version["number"] != target]
            persistent_weak_classes = []
            review_queue = None
        target_trends = []
        if metadata["task"] == "regression":
            for group in _target_slice_groups(records[0]):
                target_trends.append({"id": group["id"], "label": group["label"],
                                      "count": len(group["indices"]), "actual_min": group["actual_min"],
                                      "actual_max": group["actual_max"],
                                      "points": [{"version": version["number"],
                                                  "mae": float(np.mean([abs(record[i]["prediction"] - record[i]["actual"])
                                                                         for i in group["indices"]]))}
                                                 for version, record in zip(versions, records)]})
        adjacent_changes = []
        for index in range(1, len(versions)):
            old_rows, new_rows = records[index - 1], records[index]
            change = {"against_version": versions[index - 1]["number"], "target_version": versions[index]["number"]}
            if metadata["task"] == "classification":
                change.update({
                    "accuracy_change": versions[index]["metrics"]["accuracy"] - versions[index - 1]["metrics"]["accuracy"],
                    "improved": sum(old["prediction"] != old["actual"] and new["prediction"] == new["actual"] for old, new in zip(old_rows, new_rows)),
                    "regressed": sum(old["prediction"] == old["actual"] and new["prediction"] != new["actual"] for old, new in zip(old_rows, new_rows)),
                })
            else:
                error_changes = [abs(new["prediction"] - new["actual"]) - abs(old["prediction"] - old["actual"]) for old, new in zip(old_rows, new_rows)]
                change.update({
                    "mae_change": versions[index]["metrics"]["mae"] - versions[index - 1]["metrics"]["mae"],
                    "improved": sum(delta < 0 for delta in error_changes),
                    "regressed": sum(delta > 0 for delta in error_changes),
                })
            adjacent_changes.append(change)
        return {"project": metadata, "target_version": target, "comparisons": comparisons, "adjacent_changes": adjacent_changes, "class_trends": class_trends, "target_trends": target_trends, "persistent_weak_classes": persistent_weak_classes, "persistent_failure_total": persistent_failure_total, "persistent_failures": persistent_failures, "review_queue": review_queue, "sample_change_total": len(sample_changes), "sample_changes": sample_changes[:100]}

    def candidate_check(self, project_id: str) -> dict:
        """Summarize the latest version against the saved baseline and human reviews."""
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if len(versions) < 2:
            raise ValueError("Add a second version before checking the latest candidate.")
        baseline_number = int(metadata.get("baseline_version", 1))
        target_number = len(versions)
        if not 1 <= baseline_number < target_number:
            raise ValueError("Choose a saved baseline earlier than the latest version.")
        baseline = versions[baseline_number - 1]
        candidate = versions[-1]
        directory = self._directory(project_id)
        old_rows = json.loads((directory / f"v{baseline_number}_predictions.json").read_text(encoding="utf-8"))["rows"]
        new_rows = json.loads((directory / f"v{target_number}_predictions.json").read_text(encoding="utf-8"))["rows"]
        if len(old_rows) != metadata["sample_count"] or len(new_rows) != len(old_rows) or any(
            old["sample_id"] != new["sample_id"] or old["actual"] != new["actual"]
            for old, new in zip(old_rows, new_rows)
        ):
            raise ValueError("Saved version predictions are not aligned to the project dataset.")

        classification = metadata["task"] == "classification"
        metric_name = "accuracy" if classification else "mae"
        before = baseline["metrics"][metric_name]
        after = candidate["metrics"][metric_name]
        metric_change = after - before
        class_changes = []
        if classification:
            old_classes = baseline["class_metrics"]
            new_classes = candidate["class_metrics"]
            if len(old_classes) != len(new_classes):
                raise ValueError("Saved class summaries are not aligned.")
            for old_class, new_class in zip(old_classes, new_classes):
                if old_class["label"] != new_class["label"] or old_class["count"] != new_class["count"]:
                    raise ValueError("Saved class summaries are not aligned.")
                class_changes.append({"label": old_class["label"], "count": old_class["count"],
                                      "baseline_accuracy": old_class["accuracy"],
                                      "candidate_accuracy": new_class["accuracy"],
                                      "change": new_class["accuracy"] - old_class["accuracy"]})
            class_changes.sort(key=lambda item: (item["change"], item["label"]))

        improved = regressed = unchanged = 0
        regression_samples = []
        for old, new in zip(old_rows, new_rows):
            if classification:
                was_correct = old["prediction"] == old["actual"]
                is_correct = new["prediction"] == new["actual"]
                if not was_correct and is_correct:
                    improved += 1
                elif was_correct and not is_correct:
                    regressed += 1
                    regression_samples.append({"sample_id": old["sample_id"], "actual": old["actual"],
                                               "baseline_prediction": old["prediction"],
                                               "candidate_prediction": new["prediction"]})
                else:
                    unchanged += 1
            else:
                old_error = abs(old["prediction"] - old["actual"])
                new_error = abs(new["prediction"] - new["actual"])
                delta = new_error - old_error
                if delta < -1e-12:
                    improved += 1
                elif delta > 1e-12:
                    regressed += 1
                    regression_samples.append({"sample_id": old["sample_id"], "actual": old["actual"],
                                               "baseline_prediction": old["prediction"],
                                               "candidate_prediction": new["prediction"],
                                               "baseline_absolute_error": old_error,
                                               "candidate_absolute_error": new_error,
                                               "error_change": delta})
                else:
                    unchanged += 1
        if not classification:
            regression_samples.sort(key=lambda item: (-item["error_change"], item["sample_id"]))

        review_data = self.sample_reviews(project_id, limit=None)
        unresolved = [item for item in review_data["reviews"] if item["status"] in {"needs_review", "investigating"}]
        changed = [item for item in review_data["reviews"] if item["changed_since_review"]]
        paired_evidence = _paired_evidence(metadata["task"], old_rows, new_rows)
        slices = _slice_diagnostics(metadata["task"], old_rows, new_rows)
        return {"project_id": project_id, "project_name": metadata["name"], "task": metadata["task"],
                "dataset": metadata["dataset"]["filename"], "sample_count": metadata["sample_count"],
                "baseline": {"number": baseline_number, "filename": baseline["filename"]},
                "candidate": {"number": target_number, "filename": candidate["filename"]},
                "metric": {"name": metric_name, "baseline": before, "candidate": after, "change": metric_change,
                           "favors_candidate": metric_change > 0 if classification else metric_change < 0},
                "paired_evidence": paired_evidence,
                "slices": slices,
                "samples": {"improved": improved, "regressed": regressed, "unchanged": unchanged,
                            "regression_examples": regression_samples[:20]},
                "classes": class_changes,
                "reviews": {"status_counts": review_data["counts"], "unresolved_count": len(unresolved),
                            "unresolved_examples": unresolved[:20], "changed_count": len(changed),
                            "changed_examples": changed[:20]},
                "interpretation": "Paired evidence on the saved labelled samples is exploratory; it is not a release decision. Review the sample and class changes before deciding."}

    @staticmethod
    def _validate_decisions(events: object, version_count: int) -> list[dict]:
        if not isinstance(events, list) or len(events) > MAX_DECISION_EVENTS:
            raise ValueError("Project decisions have an invalid format or count.")
        for event in events:
            if not isinstance(event, dict) or event.get("status") not in DECISION_STATUSES:
                raise ValueError("Project decision has an invalid status.")
            if type(event.get("baseline_version")) is not int or type(event.get("candidate_version")) is not int or not 1 <= event["baseline_version"] < event["candidate_version"] <= version_count:
                raise ValueError("Project decision references invalid versions.")
            if not isinstance(event.get("note"), str) or not 1 <= len(event["note"]) <= 500 or any(ord(char) < 32 and char != "\n" for char in event["note"]):
                raise ValueError("Project decision has an invalid note.")
            if not isinstance(event.get("created_at"), str) or not isinstance(event.get("snapshot"), str) or not re.fullmatch(r"[0-9a-f]{64}", event["snapshot"]):
                raise ValueError("Project decision has an invalid snapshot.")
        return events

    def _decision_snapshot(self, directory: Path, metadata: dict, baseline_number: int | None = None,
                           candidate_number: int | None = None) -> str:
        baseline_number = int(metadata.get("baseline_version", 1)) if baseline_number is None else baseline_number
        candidate_number = len(metadata["versions"]) if candidate_number is None else candidate_number
        review_path = directory / "review_notes.json"
        payload = {
            "baseline_version": baseline_number,
            "candidate_version": candidate_number,
            "baseline_model": metadata["versions"][baseline_number - 1]["fingerprint"],
            "candidate_model": metadata["versions"][candidate_number - 1]["fingerprint"],
            "baseline_metrics": metadata["versions"][baseline_number - 1]["metrics"],
            "candidate_metrics": metadata["versions"][candidate_number - 1]["metrics"],
            "baseline_classes": metadata["versions"][baseline_number - 1].get("class_metrics"),
            "candidate_classes": metadata["versions"][candidate_number - 1].get("class_metrics"),
            "dataset": metadata["dataset"],
            "baseline_predictions": hashlib.sha256((directory / f"v{baseline_number}_predictions.json").read_bytes()).hexdigest(),
            "candidate_predictions": hashlib.sha256((directory / f"v{candidate_number}_predictions.json").read_bytes()).hexdigest(),
            "reviews": hashlib.sha256(review_path.read_bytes() if review_path.is_file() else b"").hexdigest(),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _decision_events(self, directory: Path, version_count: int) -> list[dict]:
        path = directory / "candidate_decisions.json"
        if path.is_file() and path.stat().st_size > MAX_DECISION_FILE_BYTES:
            raise ValueError("Project decisions exceed the 1 MB limit.")
        return self._validate_decisions(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else [], version_count)

    def candidate_decisions(self, project_id: str) -> dict:
        directory = self._directory(project_id)
        metadata = self._read(directory)
        if len(metadata["versions"]) < 2:
            raise ValueError("Add a second version before reviewing a candidate.")
        events = self._decision_events(directory, len(metadata["versions"]))
        snapshot = self._decision_snapshot(directory, metadata)
        latest = events[-1] if events else None
        return {"latest": {**latest, "current": latest["snapshot"] == snapshot} if latest else None,
                "history": [{**event, "current": event["snapshot"] == snapshot} for event in reversed(events[-20:])],
                "total": len(events), "baseline_version": int(metadata.get("baseline_version", 1)),
                "candidate_version": len(metadata["versions"])}

    def decision_timeline(self, project_id: str) -> dict:
        """Show the most recent human decision for each saved version.

        Freshness here describes the recorded pair and review evidence. It does
        not claim that a past approval automatically applies to the newest model.
        """
        directory = self._directory(project_id)
        metadata = self._read(directory)
        versions = metadata["versions"]
        events = self._decision_events(directory, len(versions))
        latest_for_version: dict[int, dict] = {}
        counts: dict[int, int] = {}
        for event in events:
            number = event["candidate_version"]
            latest_for_version[number] = event
            counts[number] = counts.get(number, 0) + 1
        rows = []
        for version in versions:
            number = version["number"]
            event = latest_for_version.get(number)
            evidence_current = bool(event and event["snapshot"] == self._decision_snapshot(
                directory, metadata, event["baseline_version"], number))
            rows.append({"version": number, "filename": version["filename"],
                         "status": event["status"] if event else None,
                         "note": event["note"] if event else None,
                         "created_at": event["created_at"] if event else None,
                         "baseline_version": event["baseline_version"] if event else None,
                         "evidence_current": evidence_current, "decision_count": counts.get(number, 0)})
        reference = next((row for row in reversed(rows[:-1]) if row["status"] == "approved" and row["evidence_current"]), None)
        return {"versions": rows, "last_approved_reference": reference,
                "total_decisions": len(events), "latest_version": len(versions),
                "note": "Past approvals apply only to their recorded model pair and review evidence; a new version requires its own human decision."}

    def export_candidate_decisions_json(self, project_id: str) -> bytes:
        directory = self._directory(project_id)
        metadata = self._read(directory)
        events = self._decision_events(directory, len(metadata["versions"]))
        return (json.dumps({"project": metadata["name"], "project_id": project_id,
                            "dataset": metadata["dataset"], "decisions": events},
                           ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    def record_candidate_decision(self, project_id: str, status: str, note: str) -> dict:
        if status not in DECISION_STATUSES:
            raise ValueError("Choose a valid candidate decision.")
        if not isinstance(note, str):
            raise ValueError("Decision note must be text.")
        note = note.strip()
        if not 1 <= len(note) <= 500 or any(ord(char) < 32 and char != "\n" for char in note):
            raise ValueError("Decision note must contain 1–500 printable characters.")
        with self._lock:
            check = self.candidate_check(project_id)
            directory = self._directory(project_id)
            metadata = self._read(directory)
            path = directory / "candidate_decisions.json"
            events = self._decision_events(directory, len(metadata["versions"]))
            if len(events) >= MAX_DECISION_EVENTS:
                raise ValueError("Project decision history has reached its 1,000-event limit.")
            events.append({"status": status, "note": note, "created_at": datetime.now(timezone.utc).isoformat(),
                           "baseline_version": check["baseline"]["number"], "candidate_version": check["candidate"]["number"],
                           "snapshot": self._decision_snapshot(directory, metadata),
                           "metric": check["metric"], "improved": check["samples"]["improved"],
                           "regressed": check["samples"]["regressed"],
                           "unresolved_reviews": check["reviews"]["unresolved_count"],
                           "changed_reviews": check["reviews"]["changed_count"]})
            encoded = json.dumps(events, ensure_ascii=False).encode("utf-8")
            if len(encoded) > MAX_DECISION_FILE_BYTES:
                raise ValueError("Project decisions exceed the 1 MB limit.")
            self._write(path, events)
        return self.candidate_decisions(project_id)

    def _review_data(self, project_id: str, category: str | None = None, class_label: str | None = None) -> tuple[dict, dict, list[dict]]:
        metadata = self.get_project(project_id)
        if metadata["task"] != "classification" or len(metadata["versions"]) < 2:
            raise ValueError("A classification project needs at least two versions for review cases.")
        if category not in {None, "regressed", "relapsed", "persistent_wrong", "improved"}:
            raise ValueError("Unknown review category.")
        classes = {item["label"] for item in metadata["versions"][0]["class_metrics"]}
        if class_label is not None and class_label not in classes:
            raise ValueError("Unknown actual class filter.")
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"] for version in metadata["versions"]]
        baseline, target = int(metadata.get("baseline_version", 1)), len(records)
        summary, rows = _review_rows(records, baseline, target)
        if category is not None:
            rows = [row for row in rows if row["category"] == category]
        if class_label is not None:
            rows = [row for row in rows if str(row["actual"]) == class_label]
        return metadata, summary, rows

    def review_cases(self, project_id: str, *, category: str | None = None,
                     class_label: str | None = None, offset: int = 0, limit: int = 50) -> dict:
        """Browse flagged classification cases without truncating the underlying result."""
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Sample offset must be non-negative and page size must be 1 to 100.")
        metadata, summary, rows = self._review_data(project_id, category, class_label)
        shown = [dict(row) for row in rows[offset:offset + limit]]
        has_images = (self._directory(project_id) / "images.zip").is_file()
        if has_images:
            image_names = self._sample_image_names(project_id)
            for row in shown:
                row["has_image"] = row["sample_id"] in image_names
        return {"project_id": project_id, "baseline_version": summary["baseline_version"],
                "target_version": summary["target_version"], "counts": summary["counts"],
                "available_classes": [item["label"] for item in summary["classes"]],
                "category": category, "class_label": class_label, "has_images": has_images,
                "total": len(rows), "offset": offset, "limit": limit,
                "has_more": offset + len(shown) < len(rows), "cases": shown}

    def export_review_csv(self, project_id: str, *, category: str | None = None,
                          class_label: str | None = None) -> bytes:
        """Export every matching case from saved predictions, without model files."""
        _, summary, rows = self._review_data(project_id, category, class_label)
        baseline, target = summary["baseline_version"], summary["target_version"]
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["category", "sample_id", "actual", "baseline_version", "baseline_prediction", "latest_version", "latest_prediction", "earlier_correct_versions"])
        for row in rows:
            writer.writerow([_safe_csv_cell(row["category"]), _safe_csv_cell(row["sample_id"]), _safe_csv_cell(row["actual"]), baseline,
                             _safe_csv_cell(row["baseline_prediction"]), target, _safe_csv_cell(row["latest_prediction"]),
                             ";".join(map(str, row["earlier_correct_versions"]))])
        return output.getvalue().encode("utf-8-sig")

    def sample_history(self, project_id: str, sample_id: str) -> dict:
        """Trace one labelled sample through every saved model version."""
        metadata = self.get_project(project_id)
        if not sample_id or len(sample_id) > 1024:
            raise ValueError("Choose a valid sample ID.")
        directory = self._directory(project_id)
        history = []
        actual = None
        for version in metadata["versions"]:
            rows = json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"]
            row = next((item for item in rows if item["sample_id"] == sample_id), None)
            if row is None:
                raise ValueError("Sample ID was not found in every saved version.")
            if actual is not None and row["actual"] != actual:
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
            actual = row["actual"]
            point = {"version": version["number"], "filename": version["filename"], "prediction": row["prediction"]}
            if metadata["task"] == "classification":
                point["correct"] = row["prediction"] == actual
                if history:
                    previous = history[-1]["correct"]
                    point["change"] = "improved" if not previous and point["correct"] else "regressed" if previous and not point["correct"] else "unchanged"
            else:
                point["absolute_error"] = abs(row["prediction"] - actual)
                if history:
                    delta = point["absolute_error"] - history[-1]["absolute_error"]
                    point["error_change"] = delta
            history.append(point)
        has_image = (directory / "images.zip").is_file() and sample_id in self._sample_image_names(project_id)
        review = self._read_review_notes(directory).get(sample_id)
        if review:
            self._validate_review_notes({sample_id: review}, {sample_id}, len(history))
            review = self._review_freshness(review, len(history), history[-1]["prediction"])
        return {"project_id": project_id, "task": metadata["task"], "sample_id": sample_id,
                "actual": actual, "has_image": has_image, "baseline_version": metadata.get("baseline_version", 1),
                "history": history, "review": review}

    def cohort_insights(self, project_id: str, *, class_label: str | None = None,
                        status: str | None = None, pattern: str | None = None,
                        offset: int = 0, limit: int | None = 50) -> dict:
        """Summarize fixed-sample outcomes across every saved version, then page cases."""
        if offset < 0 or (limit is not None and not 1 <= limit <= 100):
            raise ValueError("Sample offset must be non-negative and page size must be 1 to 100.")
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if len(versions) < 2:
            raise ValueError("Add a later version to inspect cross-version cohorts.")
        classification = metadata["task"] == "classification"
        allowed = {None, "never_correct", "lost_prior_success", "latest_correct"} if classification else {None, "behind_sample_best", "latest_sample_best"}
        if status not in allowed:
            raise ValueError("Unknown cohort status filter.")
        if pattern not in {None, "unstable", "stable"}:
            raise ValueError("Unknown stability pattern filter.")
        if classification:
            classes = {item["label"] for item in versions[0]["class_metrics"]}
            if class_label is not None and class_label not in classes:
                raise ValueError("Unknown actual class filter.")
            class_summary = []
            for item in versions[0]["class_metrics"]:
                label = item["label"]
                best = max(versions, key=lambda version: next(entry["accuracy"] for entry in version["class_metrics"] if entry["label"] == label))
                best_accuracy = next(entry["accuracy"] for entry in best["class_metrics"] if entry["label"] == label)
                latest_accuracy = next(entry["accuracy"] for entry in versions[-1]["class_metrics"] if entry["label"] == label)
                class_summary.append({"label": label, "count": item["count"], "best_version": best["number"],
                                      "best_accuracy": best_accuracy, "latest_accuracy": latest_accuracy,
                                      "gap_to_best": best_accuracy - latest_accuracy,
                                      "never_correct": 0, "lost_prior_success": 0, "latest_correct": 0})
            class_lookup = {item["label"]: item for item in class_summary}
            counts = {"never_correct": 0, "lost_prior_success": 0, "latest_correct": 0}
        else:
            if class_label is not None:
                raise ValueError("Class filters are only available for classification projects.")
            class_summary = []
            counts = {"behind_sample_best": 0, "latest_sample_best": 0}
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"] for version in versions]
        rows = []
        unstable_count = 0
        selected_unstable_count = 0
        selected_sample_count = 0
        gap_total = 0.0
        trajectory = [{"version": version["number"], "filename": version["filename"],
                       **({"never_correct": 0, "lost_prior_success": 0, "correct": 0} if classification else
                          {"behind_best_so_far": 0, "at_best_so_far": 0, "gap_total": 0.0})}
                      for version in versions]
        for aligned in zip(*records, strict=True):
            first = aligned[0]
            if any(item["sample_id"] != first["sample_id"] or item["actual"] != first["actual"] for item in aligned):
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
            actual = first["actual"]
            in_class = class_label is None or str(actual) == class_label
            if in_class:
                selected_sample_count += 1
            if classification:
                outcomes = [item["prediction"] == actual for item in aligned]
                correct_versions = [index + 1 for index, correct in enumerate(outcomes) if correct]
                switches = sum(before != after for before, after in zip(outcomes, outcomes[1:]))
                unstable = switches >= 2
                if class_label is None or str(actual) == class_label:
                    seen_correct = False
                    for index, item in enumerate(aligned):
                        correct = item["prediction"] == actual
                        point = trajectory[index]
                        if correct:
                            point["correct"] += 1
                        elif seen_correct:
                            point["lost_prior_success"] += 1
                        else:
                            point["never_correct"] += 1
                        seen_correct |= correct
                category = "latest_correct" if len(versions) in correct_versions else "lost_prior_success" if correct_versions else "never_correct"
                counts[category] += 1
                class_lookup[str(actual)][category] += 1
                row = {"sample_id": first["sample_id"], "actual": actual,
                       "latest_prediction": aligned[-1]["prediction"], "status": category,
                       "correct_versions": correct_versions, "version_outcomes": outcomes,
                       "direction_changes": switches}
            else:
                errors = [abs(item["prediction"] - actual) for item in aligned]
                directions = [1 if next_error - error > 1e-12 else -1 if error - next_error > 1e-12 else 0
                              for error, next_error in zip(errors, errors[1:])]
                nonzero_directions = [direction for direction in directions if direction]
                reversals = sum(before != after for before, after in zip(nonzero_directions, nonzero_directions[1:]))
                unstable = reversals >= 1
                best_so_far = float("inf")
                for index, error in enumerate(errors):
                    best_so_far = min(best_so_far, error)
                    point = trajectory[index]
                    running_gap = max(0.0, error - best_so_far)
                    point["gap_total"] += running_gap
                    point["at_best_so_far" if running_gap <= 1e-12 else "behind_best_so_far"] += 1
                best_index = min(range(len(errors)), key=lambda index: (errors[index], -index))
                gap = max(0.0, errors[-1] - errors[best_index])
                category = "latest_sample_best" if gap <= 1e-12 else "behind_sample_best"
                counts[category] += 1
                gap_total += gap
                row = {"sample_id": first["sample_id"], "actual": actual,
                       "latest_prediction": aligned[-1]["prediction"], "status": category,
                       "best_version": best_index + 1, "best_error": errors[best_index],
                       "latest_error": errors[-1], "gap_to_sample_best": gap,
                       "version_errors": errors, "direction_changes": reversals}
            unstable_count += unstable
            if in_class:
                selected_unstable_count += unstable
            if in_class and (status is None or status == category) and (pattern is None or (pattern == "unstable") == unstable):
                rows.append(row)
        if classification:
            rows.sort(key=lambda item: (-item["direction_changes"],
                                        {"never_correct": 0, "lost_prior_success": 1, "latest_correct": 2}[item["status"]],
                                        item["sample_id"]))
            class_summary.sort(key=lambda item: (-item["gap_to_best"], -item["lost_prior_success"], item["label"]))
        else:
            rows.sort(key=lambda item: (-item["direction_changes"], -item["gap_to_sample_best"], item["sample_id"]))
        if not classification:
            for point in trajectory:
                point["mean_gap_to_best_so_far"] = point.pop("gap_total") / len(records[0])
        shown = [dict(item) for item in (rows[offset:] if limit is None else rows[offset:offset + limit])]
        image_names = self._sample_image_names(project_id) if (directory / "images.zip").is_file() else {}
        for item in shown:
            item["has_image"] = item["sample_id"] in image_names
        return {"project_id": project_id, "task": metadata["task"], "latest_version": len(versions),
                "sample_count": len(records[0]), "counts": counts, "classes": class_summary,
                "stability": {"unstable": unstable_count, "stable": len(records[0]) - unstable_count,
                              "selected_unstable": selected_unstable_count,
                              "selected_stable": selected_sample_count - selected_unstable_count},
                "trajectory": trajectory,
                "trajectory_sample_count": class_lookup[class_label]["count"] if class_label is not None else len(records[0]),
                "mean_gap_to_sample_best": gap_total / len(records[0]) if not classification else None,
                "class_label": class_label, "status": status, "pattern": pattern,
                "total": len(rows), "offset": offset,
                "limit": limit if limit is not None else len(rows), "has_more": offset + len(shown) < len(rows), "cases": shown,
                "has_images": bool(image_names)}

    def export_cohort_csv(self, project_id: str, *, class_label: str | None = None,
                          status: str | None = None, pattern: str | None = None) -> bytes:
        """Export all matching cross-version cases; keep the page-size API bounded."""
        result = self.cohort_insights(project_id, class_label=class_label, status=status,
                                      pattern=pattern, limit=None)
        output = StringIO()
        writer = csv.writer(output)
        if result["task"] == "classification":
            writer.writerow(["sample_id", "actual", "latest_version", "latest_prediction", "status",
                             "correct_versions", "correctness_switches", "version_outcomes"])
            for row in result["cases"]:
                writer.writerow([_safe_csv_cell(row["sample_id"]), _safe_csv_cell(row["actual"]),
                                 result["latest_version"], _safe_csv_cell(row["latest_prediction"]),
                                 row["status"], ";".join(map(str, row["correct_versions"])),
                                 row["direction_changes"], ";".join("correct" if value else "wrong" for value in row["version_outcomes"])])
        else:
            writer.writerow(["sample_id", "actual", "latest_version", "latest_prediction", "status",
                             "best_version", "best_absolute_error", "latest_absolute_error", "gap_to_sample_best",
                             "error_direction_reversals", "version_absolute_errors"])
            for row in result["cases"]:
                writer.writerow([_safe_csv_cell(row["sample_id"]), row["actual"], result["latest_version"],
                                 row["latest_prediction"], row["status"], row["best_version"],
                                 row["best_error"], row["latest_error"], row["gap_to_sample_best"],
                                 row["direction_changes"], ";".join(str(value) for value in row["version_errors"])])
        return output.getvalue().encode("utf-8-sig")

    def _history_frontier_data(self, project_id: str) -> tuple[dict, list[dict], dict, list[dict]]:
        """Compare the newest saved predictions with the full earlier history."""
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if len(versions) < 2:
            raise ValueError("Add a later version to inspect the historical frontier.")
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"]
                   for version in versions]
        classification = metadata["task"] == "classification"
        labels = [item["label"] for item in versions[0]["class_metrics"]] if classification else []
        classes = {label: {"label": label, "samples": 0, "newly_solved": 0, "newly_broken": 0,
                           "latest_correct_mixed": 0, "latest_wrong_mixed": 0,
                           "always_correct": 0, "never_correct": 0} for label in labels}
        categories = (["newly_solved", "newly_broken", "latest_correct_mixed", "latest_wrong_mixed",
                       "always_correct", "never_correct"] if classification else
                      ["new_best", "new_worst", "within_history"])
        counts = dict.fromkeys(categories, 0)
        rows = []
        for aligned in zip(*records, strict=True):
            first = aligned[0]
            if any(item["sample_id"] != first["sample_id"] or item["actual"] != first["actual"] for item in aligned):
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
            actual = first["actual"]
            latest = aligned[-1]
            if classification:
                prior_correct = sum(item["prediction"] == actual for item in aligned[:-1])
                prior_count = len(aligned) - 1
                latest_correct = latest["prediction"] == actual
                if latest_correct:
                    category = "newly_solved" if prior_correct == 0 else "always_correct" if prior_correct == prior_count else "latest_correct_mixed"
                else:
                    category = "never_correct" if prior_correct == 0 else "newly_broken" if prior_correct == prior_count else "latest_wrong_mixed"
                classes[str(actual)]["samples"] += 1
                classes[str(actual)][category] += 1
                row = {"sample_id": first["sample_id"], "actual": actual,
                       "latest_prediction": latest["prediction"], "category": category,
                       "prior_correct": prior_correct, "prior_count": prior_count,
                       "latest_correct": latest_correct}
            else:
                prior_errors = [abs(item["prediction"] - actual) for item in aligned[:-1]]
                latest_error = abs(latest["prediction"] - actual)
                prior_best = min(prior_errors)
                prior_worst = max(prior_errors)
                category = ("new_best" if latest_error < prior_best - 1e-12 else
                            "new_worst" if latest_error > prior_worst + 1e-12 else "within_history")
                row = {"sample_id": first["sample_id"], "actual": actual,
                       "latest_prediction": latest["prediction"], "category": category,
                       "prior_best_error": prior_best, "prior_worst_error": prior_worst,
                       "latest_error": latest_error, "change_from_prior_best": latest_error - prior_best}
            counts[category] += 1
            rows.append(row)
        return metadata, rows, counts, list(classes.values())

    def history_frontier(self, project_id: str, *, category: str | None = None,
                         class_label: str | None = None, offset: int = 0, limit: int = 50) -> dict:
        """Page fixed-sample cases at the latest version's historical frontier."""
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Sample offset must be non-negative and page size must be 1 to 100.")
        metadata, rows, counts, classes = self._history_frontier_data(project_id)
        allowed_categories = set(counts) | ({"latest_correct", "latest_wrong"} if metadata["task"] == "classification" else set())
        if category is not None and category not in allowed_categories:
            raise ValueError("Unknown historical frontier category.")
        if class_label is not None and (metadata["task"] != "classification" or class_label not in {item["label"] for item in classes}):
            raise ValueError("Unknown actual class filter.")
        filtered = [row for row in rows if (category is None or row["category"] == category
                    or category == "latest_correct" and row.get("latest_correct")
                    or category == "latest_wrong" and row.get("latest_correct") is False)
                    and (class_label is None or str(row["actual"]) == class_label)]
        priority = {key: index for index, key in enumerate(counts)}
        filtered.sort(key=lambda row: (priority[row["category"]], row["sample_id"]))
        shown = [dict(row) for row in filtered[offset:offset + limit]]
        directory = self._directory(project_id)
        image_names = self._sample_image_names(project_id) if (directory / "images.zip").is_file() else {}
        for row in shown:
            row["has_image"] = row["sample_id"] in image_names
        return {"project_id": project_id, "task": metadata["task"],
                "latest_version": len(metadata["versions"]), "previous_versions": len(metadata["versions"]) - 1,
                "sample_count": len(rows), "counts": counts, "classes": classes,
                "category": category, "class_label": class_label,
                "total": len(filtered), "offset": offset, "limit": limit,
                "has_more": offset + len(shown) < len(filtered), "has_images": bool(image_names),
                "cases": shown}

    def export_history_frontier_csv(self, project_id: str, *, category: str | None = None,
                                    class_label: str | None = None) -> bytes:
        """Export every filtered case without page truncation or model execution."""
        metadata, rows, counts, classes = self._history_frontier_data(project_id)
        allowed_categories = set(counts) | ({"latest_correct", "latest_wrong"} if metadata["task"] == "classification" else set())
        if category is not None and category not in allowed_categories:
            raise ValueError("Unknown historical frontier category.")
        if class_label is not None and (metadata["task"] != "classification" or class_label not in {item["label"] for item in classes}):
            raise ValueError("Unknown actual class filter.")
        output = StringIO()
        writer = csv.writer(output)
        classification = metadata["task"] == "classification"
        if classification:
            writer.writerow(["sample_id", "actual", "latest_version", "latest_prediction", "category",
                             "prior_correct", "prior_versions", "latest_correct"])
        else:
            writer.writerow(["sample_id", "actual", "latest_version", "latest_prediction", "category",
                             "prior_best_absolute_error", "prior_worst_absolute_error", "latest_absolute_error",
                             "change_from_prior_best"])
        for row in rows:
            matches_category = category is None or row["category"] == category or (
                category == "latest_correct" and row.get("latest_correct") is True) or (
                category == "latest_wrong" and row.get("latest_correct") is False)
            if not matches_category or (class_label is not None and str(row["actual"]) != class_label):
                continue
            shared = [_safe_csv_cell(row["sample_id"]), _safe_csv_cell(row["actual"]), len(metadata["versions"]),
                      _safe_csv_cell(row["latest_prediction"]), row["category"]]
            if classification:
                writer.writerow(shared + [row["prior_correct"], row["prior_count"], row["latest_correct"]])
            else:
                writer.writerow(shared + [row["prior_best_error"], row["prior_worst_error"],
                                          row["latest_error"], row["change_from_prior_best"]])
        return output.getvalue().encode("utf-8-sig")

    def version_matrix(self, project_id: str, *, start: int | None = None, limit: int = 20) -> dict:
        """Compare every pair in a bounded chronological window of saved versions."""
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if len(versions) < 2:
            raise ValueError("Add a second version to compare saved models.")
        if not 2 <= limit <= 20:
            raise ValueError("Matrix window size must be between 2 and 20 versions.")
        if start is None:
            start = max(1, len(versions) - limit + 1)
        if start < 1 or start >= len(versions):
            raise ValueError("Matrix start must leave at least two saved versions.")
        window = versions[start - 1:start - 1 + limit]
        if len(window) < 2:
            raise ValueError("Matrix window must contain at least two saved versions.")
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"]
                   for version in window]
        first = records[0]
        for rows in records[1:]:
            if len(rows) != len(first) or any(
                old["sample_id"] != new["sample_id"] or old["actual"] != new["actual"]
                for old, new in zip(first, rows)
            ):
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
        if len(first) != metadata["sample_count"]:
            raise ValueError("Saved version predictions are not aligned to the project dataset.")
        classification = metadata["task"] == "classification"
        pairs = []
        for old_index, earlier in enumerate(window):
            old_rows = records[old_index]
            for new_index in range(old_index + 1, len(window)):
                later = window[new_index]
                new_rows = records[new_index]
                pair = {"earlier": earlier["number"], "later": later["number"],
                        "earlier_filename": earlier["filename"], "later_filename": later["filename"],
                        "sample_count": len(first)}
                if classification:
                    agreement = sum(old["prediction"] == new["prediction"] for old, new in zip(old_rows, new_rows))
                    improved = sum(old["prediction"] != old["actual"] and new["prediction"] == new["actual"]
                                   for old, new in zip(old_rows, new_rows))
                    regressed = sum(old["prediction"] == old["actual"] and new["prediction"] != new["actual"]
                                    for old, new in zip(old_rows, new_rows))
                    pair.update({"agreement_count": agreement, "agreement_rate": agreement / len(first),
                                 "disagreement_count": len(first) - agreement,
                                 "improved": improved, "regressed": regressed,
                                 "accuracy_change": later["metrics"]["accuracy"] - earlier["metrics"]["accuracy"]})
                else:
                    prediction_gaps = [abs(new["prediction"] - old["prediction"])
                                       for old, new in zip(old_rows, new_rows)]
                    error_changes = [abs(new["prediction"] - new["actual"]) - abs(old["prediction"] - old["actual"])
                                     for old, new in zip(old_rows, new_rows)]
                    pair.update({"mean_prediction_gap": sum(prediction_gaps) / len(first),
                                 "max_prediction_gap": max(prediction_gaps),
                                 "improved": sum(delta < -1e-12 for delta in error_changes),
                                 "regressed": sum(delta > 1e-12 for delta in error_changes),
                                 "unchanged": sum(abs(delta) <= 1e-12 for delta in error_changes),
                                 "mae_change": later["metrics"]["mae"] - earlier["metrics"]["mae"]})
                pairs.append(pair)
        version_summaries = [{"number": item["number"], "filename": item["filename"],
                              "metric": item["metrics"]["accuracy" if classification else "mae"],
                              "class_metrics": item["class_metrics"] if classification else []}
                             for item in window]
        return {"project_id": project_id, "task": metadata["task"], "sample_count": len(first),
                "total_versions": len(versions), "start": start, "limit": limit,
                "versions": version_summaries, "pairs": pairs}

    def export_version_matrix_csv(self, project_id: str, *, start: int | None = None,
                                  limit: int = 20) -> bytes:
        """Export all pair summaries in the selected matrix window."""
        result = self.version_matrix(project_id, start=start, limit=limit)
        classification = result["task"] == "classification"
        output = StringIO()
        writer = csv.writer(output)
        shared = ["earlier_version", "earlier_filename", "later_version", "later_filename", "samples"]
        writer.writerow(shared + (["prediction_agreement", "disagreements", "wrong_to_correct",
                                   "correct_to_wrong", "accuracy_change"] if classification else
                                  ["mean_prediction_gap", "max_prediction_gap", "lower_error_samples",
                                   "higher_error_samples", "equal_error_samples", "mae_change"]))
        for pair in result["pairs"]:
            row = [pair["earlier"], _safe_csv_cell(pair["earlier_filename"]), pair["later"],
                   _safe_csv_cell(pair["later_filename"]), pair["sample_count"]]
            if classification:
                row += [pair["agreement_rate"], pair["disagreement_count"], pair["improved"],
                        pair["regressed"], pair["accuracy_change"]]
            else:
                row += [pair["mean_prediction_gap"], pair["max_prediction_gap"], pair["improved"],
                        pair["regressed"], pair["unchanged"], pair["mae_change"]]
            writer.writerow(row)
        return output.getvalue().encode("utf-8-sig")

    def export_version_class_matrix_csv(self, project_id: str, *, start: int | None = None,
                                        limit: int = 20) -> bytes:
        """Export per-class accuracy for each version in a matrix window."""
        result = self.version_matrix(project_id, start=start, limit=limit)
        if result["task"] != "classification":
            raise ValueError("Class accuracy is only available for classification projects.")
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["version", "filename", "actual_class", "samples", "accuracy"])
        for version in result["versions"]:
            for item in version["class_metrics"]:
                writer.writerow([version["number"], _safe_csv_cell(version["filename"]),
                                 _safe_csv_cell(item["label"]), item["count"], item["accuracy"]])
        return output.getvalue().encode("utf-8-sig")

    def _prediction_consensus_data(self, project_id: str) -> tuple[dict, list[dict], dict, list[dict]]:
        """Summarize disagreement across all saved predictions without loading model files."""
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if len(versions) < 2:
            raise ValueError("Add a second version to inspect prediction consensus.")
        directory = self._directory(project_id)
        records = [json.loads((directory / f"v{version['number']}_predictions.json").read_text(encoding="utf-8"))["rows"]
                   for version in versions]
        if any(len(rows) != metadata["sample_count"] for rows in records):
            raise ValueError("Saved version predictions are not aligned to the project dataset.")
        classification = metadata["task"] == "classification"
        statuses = (["unanimous_correct", "unanimous_wrong", "plurality_correct", "plurality_wrong", "tied_vote"]
                    if classification else ["latest_new_high", "latest_new_low", "within_prior_range"])
        counts = dict.fromkeys(statuses, 0)
        class_summary = {item["label"]: {"label": item["label"], "samples": 0, **dict.fromkeys(statuses, 0)}
                         for item in versions[0]["class_metrics"]} if classification else {}
        cases = []
        for aligned in zip(*records, strict=True):
            first = aligned[0]
            if any(item["sample_id"] != first["sample_id"] or item["actual"] != first["actual"] for item in aligned):
                raise ValueError("Saved version predictions are not aligned to the project dataset.")
            actual = first["actual"]
            predictions = [item["prediction"] for item in aligned]
            case = {"sample_id": first["sample_id"], "actual": actual,
                    "latest_prediction": predictions[-1], "predictions": predictions}
            if classification:
                votes = Counter(predictions)
                highest = max(votes.values())
                winners = [label for label, count in votes.items() if count == highest]
                mode = winners[0] if len(winners) == 1 else None
                if mode is None:
                    status = "tied_vote"
                elif highest == len(predictions):
                    status = "unanimous_correct" if mode == actual else "unanimous_wrong"
                else:
                    status = "plurality_correct" if mode == actual else "plurality_wrong"
                case.update({"status": status, "consensus_prediction": mode,
                             "consensus_support": highest, "support_rate": highest / len(predictions),
                             "distinct_predictions": len(votes),
                             "latest_differs": mode is not None and predictions[-1] != mode,
                             "correct_versions": sum(value == actual for value in predictions)})
                class_summary[actual]["samples"] += 1
                class_summary[actual][status] += 1
            else:
                prior = predictions[:-1]
                latest = predictions[-1]
                low, high = min(prior), max(prior)
                prior_median = float(np.median(prior))
                status = ("latest_new_high" if latest > high + 1e-12 else
                          "latest_new_low" if latest < low - 1e-12 else "within_prior_range")
                case.update({"status": status, "prediction_range": max(predictions) - min(predictions),
                             "prior_median": prior_median, "latest_minus_prior_median": latest - prior_median,
                             "prior_low": low, "prior_high": high,
                             "prediction_std": float(np.std(predictions))})
            counts[status] += 1
            cases.append(case)
        if classification:
            cases.sort(key=lambda item: (-item["distinct_predictions"], item["support_rate"],
                                         not item["latest_differs"], item["sample_id"]))
        else:
            cases.sort(key=lambda item: (-item["prediction_range"], item["sample_id"]))
        return metadata, cases, counts, list(class_summary.values())

    @staticmethod
    def _select_prediction_consensus(metadata: dict, cases: list[dict], counts: dict, classes: list[dict],
                                     status: str | None, class_label: str | None,
                                     latest_differs: bool) -> list[dict]:
        if status is not None and status not in counts:
            raise ValueError("Unknown prediction consensus status.")
        if class_label is not None and (metadata["task"] != "classification" or class_label not in {item["label"] for item in classes}):
            raise ValueError("Unknown actual class filter.")
        if latest_differs and metadata["task"] != "classification":
            raise ValueError("Latest-versus-consensus filtering requires classification.")
        return [item for item in cases if (status is None or item["status"] == status)
                and (class_label is None or item["actual"] == class_label)
                and (not latest_differs or item["latest_differs"])]

    def prediction_consensus(self, project_id: str, *, status: str | None = None,
                             class_label: str | None = None, latest_differs: bool = False,
                             offset: int = 0, limit: int = 50) -> dict:
        """Page samples ranked by disagreement across the whole version timeline."""
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Sample offset must be non-negative and page size must be 1 to 100.")
        metadata, cases, counts, classes = self._prediction_consensus_data(project_id)
        filtered = self._select_prediction_consensus(metadata, cases, counts, classes,
                                                      status, class_label, latest_differs)
        shown = [dict(item) for item in filtered[offset:offset + limit]]
        directory = self._directory(project_id)
        image_names = self._sample_image_names(project_id) if (directory / "images.zip").is_file() else {}
        for item in shown:
            item["has_image"] = item["sample_id"] in image_names
        return {"project_id": project_id, "task": metadata["task"], "version_count": len(metadata["versions"]),
                "sample_count": metadata["sample_count"], "counts": counts, "classes": classes,
                "status": status, "class_label": class_label, "latest_differs": latest_differs,
                "total": len(filtered), "offset": offset, "limit": limit,
                "has_more": offset + len(shown) < len(filtered), "has_images": bool(image_names),
                "cases": shown}

    def export_prediction_consensus_csv(self, project_id: str, *, status: str | None = None,
                                        class_label: str | None = None, latest_differs: bool = False) -> bytes:
        """Export all matching consensus cases, including rows beyond the UI page."""
        metadata, cases, counts, classes = self._prediction_consensus_data(project_id)
        filtered = self._select_prediction_consensus(metadata, cases, counts, classes,
                                                      status, class_label, latest_differs)
        output = StringIO()
        writer = csv.writer(output)
        classification = metadata["task"] == "classification"
        writer.writerow(["sample_id", "actual", "status", "latest_prediction"] +
                        (["consensus_prediction", "consensus_support", "support_rate", "distinct_predictions",
                          "correct_versions", "latest_differs"] if classification else
                         ["prediction_range", "prediction_std", "prior_median", "latest_minus_prior_median"])
                        + [f"v{number}_prediction" for number in range(1, len(metadata["versions"]) + 1)])
        for item in filtered:
            shared = [_safe_csv_cell(item["sample_id"]), _safe_csv_cell(item["actual"]), item["status"],
                      _safe_csv_cell(item["latest_prediction"])]
            if classification:
                shared += [_safe_csv_cell(item["consensus_prediction"]) if item["consensus_prediction"] is not None else "",
                           item["consensus_support"], item["support_rate"], item["distinct_predictions"],
                           item["correct_versions"], item["latest_differs"]]
            else:
                shared += [item["prediction_range"], item["prediction_std"], item["prior_median"],
                           item["latest_minus_prior_median"]]
            writer.writerow(shared + [_safe_csv_cell(value) for value in item["predictions"]])
        return output.getvalue().encode("utf-8-sig")

    def compare_pair(
        self, project_id: str, against: int, target: int | None = None,
        *, status: str | None = None, class_label: str | None = None,
        target_slice: str | None = None,
        offset: int = 0, limit: int = 100,
    ) -> dict:
        """Inspect any two distinct versions in reference-to-candidate order."""
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Sample offset must be non-negative and page size must be 1 to 100.")
        metadata = self.get_project(project_id)
        versions = metadata["versions"]
        if target is None:
            target = len(versions)
        if not (1 <= against <= len(versions) and 1 <= target <= len(versions) and against != target):
            raise ValueError("Choose two different saved versions.")
        directory = self._directory(project_id)
        old_rows = json.loads((directory / f"v{against}_predictions.json").read_text(encoding="utf-8"))["rows"]
        new_rows = json.loads((directory / f"v{target}_predictions.json").read_text(encoding="utf-8"))["rows"]
        if len(old_rows) != len(new_rows) or any(
            old["sample_id"] != new["sample_id"] or old["actual"] != new["actual"]
            for old, new in zip(old_rows, new_rows)
        ):
            raise ValueError("Saved version predictions are not aligned to the project dataset.")
        if target_slice is not None and metadata["task"] != "regression":
            raise ValueError("Target-range filters are only available for regression projects.")
        slices = _slice_diagnostics(metadata["task"], old_rows, new_rows)
        target_groups = _target_slice_groups(old_rows) if metadata["task"] == "regression" else []
        if target_slice is not None and target_slice not in {group["id"] for group in target_groups}:
            raise ValueError("Unknown target range filter.")

        samples = []
        if metadata["task"] == "classification":
            if status not in {None, "wrong_to_correct", "correct_to_wrong", "changed_same_correctness"}:
                raise ValueError("Unknown classification transition filter.")
            class_changes = []
            if len(versions[against - 1]["class_metrics"]) != len(versions[target - 1]["class_metrics"]):
                raise ValueError("Saved class summaries are not aligned.")
            for old_class, new_class in zip(versions[against - 1]["class_metrics"], versions[target - 1]["class_metrics"]):
                if old_class["label"] != new_class["label"] or old_class["count"] != new_class["count"]:
                    raise ValueError("Saved class summaries are not aligned.")
                class_changes.append({
                    "label": old_class["label"], "count": old_class["count"],
                    "old_accuracy": old_class["accuracy"], "new_accuracy": new_class["accuracy"],
                    "change": new_class["accuracy"] - old_class["accuracy"],
                })
            improved = regressed = agreement = 0
            for old, new in zip(old_rows, new_rows):
                old_correct = old["prediction"] == old["actual"]
                new_correct = new["prediction"] == new["actual"]
                improved += not old_correct and new_correct
                regressed += old_correct and not new_correct
                agreement += old["prediction"] == new["prediction"]
                if old["prediction"] != new["prediction"]:
                    samples.append({
                        "sample_id": old["sample_id"], "actual": old["actual"],
                        "old_prediction": old["prediction"], "new_prediction": new["prediction"],
                        "transition": "wrong_to_correct" if not old_correct and new_correct else
                        "correct_to_wrong" if old_correct and not new_correct else "changed_same_correctness",
                    })
            summary = {"improved": improved, "regressed": regressed, "prediction_agreement": agreement / len(old_rows)}
            available_classes = [item["label"] for item in class_changes]
            if class_label is not None and class_label not in available_classes:
                raise ValueError("Unknown actual class filter.")
        else:
            if status not in {None, "improved", "worsened"}:
                raise ValueError("Unknown regression outcome filter.")
            if class_label is not None:
                raise ValueError("Class filters are only available for classification projects.")
            class_changes = []
            improved = regressed = 0
            for old, new in zip(old_rows, new_rows):
                old_error = abs(old["prediction"] - old["actual"])
                new_error = abs(new["prediction"] - new["actual"])
                change = new_error - old_error
                improved += change < 0
                regressed += change > 0
                if change:
                    samples.append({
                        "sample_id": old["sample_id"], "actual": old["actual"],
                        "old_prediction": old["prediction"], "new_prediction": new["prediction"],
                        "old_error": old_error, "new_error": new_error, "error_change": change,
                    })
            samples.sort(key=lambda item: abs(item["error_change"]), reverse=True)
            summary = {"improved": improved, "regressed": regressed}
            available_classes = []
        unfiltered_total = len(samples)
        if class_label is not None:
            samples = [sample for sample in samples if sample["actual"] == class_label]
        if target_slice is not None:
            allowed = {old_rows[index]["sample_id"] for group in target_groups if group["id"] == target_slice
                       for index in group["indices"]}
            samples = [sample for sample in samples if sample["sample_id"] in allowed]
        if status is not None:
            if metadata["task"] == "classification":
                samples = [sample for sample in samples if sample["transition"] == status]
            else:
                samples = [sample for sample in samples if ("improved" if sample["error_change"] < 0 else "worsened") == status]
        filtered_total = len(samples)
        shown = samples[offset:offset + limit]
        has_images = (directory / "images.zip").is_file()
        if has_images:
            image_names = self._sample_image_names(project_id)
            for sample in shown:
                sample["has_image"] = sample["sample_id"] in image_names
        paired_evidence = _paired_evidence(metadata["task"], old_rows, new_rows)
        return {
            "task": metadata["task"], "against_version": versions[against - 1],
            "target_version": versions[target - 1], "summary": summary,
            "paired_evidence": paired_evidence,
            "slices": slices,
            "target_slices": [{key: value for key, value in group.items() if key != "indices"} for group in target_groups],
            "has_images": has_images,
            "class_changes": class_changes, "available_classes": available_classes,
            "sample_change_total": filtered_total,
            "unfiltered_sample_change_total": unfiltered_total,
            "sample_offset": offset, "sample_limit": limit,
            "has_more_samples": offset + len(shown) < filtered_total,
            "sample_changes": shown,
        }
