"""Local-only HTTP server for generated dashboard reports."""

from __future__ import annotations

import json
from email.parser import BytesParser
from email.policy import default
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from xai_regression.projects import ProjectStore

from xai_regression.upload_comparison import (
    compare_upload_payloads,
    explain_upload_sample,
    summarize_upload_models,
    validate_upload_models,
)
from xai_regression.regression_comparison import (
    compare_regression_upload_payloads,
    summarize_regression_upload_models,
    validate_regression_upload_models,
)


REPORT_ROUTE = "/data/report.json"
BENCHMARK_ROUTE = "/data/benchmarks.json"
PORTFOLIO_ROUTE = "/data/portfolio.json"
ROBUSTNESS_ROUTE = "/data/robustness.json"
CLASSIFICATION_COMPARE_ROUTE = "/api/classification/compare"
CLASSIFICATION_EXPLANATION_ROUTE = "/api/classification/sample-explanation"
CLASSIFICATION_OVERVIEW_ROUTE = "/api/classification/overview"
CLASSIFICATION_VALIDATE_ROUTE = "/api/classification/validate"
REGRESSION_COMPARE_ROUTE = "/api/regression/compare"
REGRESSION_OVERVIEW_ROUTE = "/api/regression/overview"
REGRESSION_VALIDATE_ROUTE = "/api/regression/validate"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
PROJECTS_ROUTE = "/api/projects"


def parse_multipart_form(content_type: str, payload: bytes) -> dict[str, tuple[str, bytes]]:
    """Parse a bounded multipart request into named in-memory file fields."""
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("Comparison requests must use multipart/form-data.")
    message = BytesParser(policy=default).parsebytes(
        (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n\r\n"
        ).encode("utf-8")
        + payload
    )
    if not message.is_multipart():
        raise ValueError("Could not parse multipart upload.")
    fields: dict[str, tuple[str, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename() or name
        fields[str(name)] = (str(filename), part.get_payload(decode=True) or b"")
    return fields


def validate_report_file(path: str | Path) -> Path:
    """Validate that a file has the unified dashboard report shape."""
    report_path = Path(path).resolve()
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Dashboard report not found: {report_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Dashboard report is not valid JSON: {report_path}") from error
    if not isinstance(report.get("methods"), list) or not isinstance(
        report.get("metrics"), list
    ):
        raise ValueError("Dashboard report must contain methods and metrics lists.")
    return report_path


def validate_benchmark_files(paths: list[str | Path] | tuple[str | Path, ...]) -> list[Path]:
    """Validate benchmark summaries and return their resolved paths."""
    validated: list[Path] = []
    for path in paths:
        benchmark_path = Path(path).resolve()
        try:
            report = json.loads(benchmark_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Dashboard benchmark report not found: {benchmark_path}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Dashboard benchmark report is not valid JSON: {benchmark_path}"
            ) from error
        if not isinstance(report.get("scenario_results"), list) or not isinstance(
            report.get("paired_control_comparisons"), list
        ):
            raise ValueError(
                "Dashboard benchmark report must contain scenario_results and "
                "paired_control_comparisons lists."
            )
        validated.append(benchmark_path)
    return validated


def validate_portfolio_file(path: str | Path | None) -> Path | None:
    """Validate the optional cross-dataset summary."""
    if path is None:
        return None
    portfolio_path = Path(path).resolve()
    try:
        report = json.loads(portfolio_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Dashboard cross-dataset report not found: {portfolio_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Dashboard cross-dataset report is not valid JSON: {portfolio_path}"
        ) from error
    if not isinstance(report.get("entries"), list) or not isinstance(
        report.get("coverage"), dict
    ):
        raise ValueError(
            "Dashboard cross-dataset report must contain entries and coverage."
        )
    return portfolio_path


def validate_robustness_file(path: str | Path | None) -> Path | None:
    """Validate the optional split-and-probe robustness summary."""
    if path is None:
        return None
    robustness_path = Path(path).resolve()
    try:
        report = json.loads(robustness_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Dashboard robustness report not found: {robustness_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Dashboard robustness report is not valid JSON: {robustness_path}"
        ) from error
    if not isinstance(report.get("dataset_summaries"), list) or not isinstance(
        report.get("split_results"), list
    ):
        raise ValueError(
            "Dashboard robustness report must contain dataset_summaries and "
            "split_results lists."
        )
    return robustness_path


def _handler_class(
    report_path: Path,
    benchmark_paths: list[Path],
    portfolio_path: Path | None,
    robustness_path: Path | None,
    project_store: ProjectStore,
):
    class DashboardRequestHandler(SimpleHTTPRequestHandler):
        def _send_json(self, status: int, value: object) -> None:
            payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):  # noqa: N802 - inherited HTTP method name
            route = urlparse(self.path).path
            project_id = None
            project_operation = None
            segments = route.strip("/").split("/")
            if route == PROJECTS_ROUTE:
                project_operation = "create"
            elif route == PROJECTS_ROUTE + "/import":
                project_operation = "import"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "versions":
                project_id = segments[2]
                project_operation = "version"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "baseline":
                project_id = segments[2]
                project_operation = "baseline"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "note":
                project_id = segments[2]
                project_operation = "note"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "sample-review":
                project_id = segments[2]
                project_operation = "sample-review"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "candidate-decisions":
                project_id = segments[2]
                project_operation = "candidate-decisions"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] == "explanations-refresh":
                project_id = segments[2]
                project_operation = "explanations-refresh"
            elif len(segments) == 4 and segments[:2] == ["api", "projects"] and segments[3] in {"rename", "archive", "delete", "restore"}:
                project_id = segments[2]
                project_operation = segments[3]
            if route not in {
                CLASSIFICATION_COMPARE_ROUTE,
                CLASSIFICATION_EXPLANATION_ROUTE,
                CLASSIFICATION_OVERVIEW_ROUTE,
                CLASSIFICATION_VALIDATE_ROUTE,
                REGRESSION_COMPARE_ROUTE,
                REGRESSION_OVERVIEW_ROUTE,
                REGRESSION_VALIDATE_ROUTE,
            } and project_operation is None:
                self._send_json(404, {"error": "Unknown API route."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1:
                    raise ValueError("The upload request is empty.")
                if length > MAX_UPLOAD_BYTES:
                    raise ValueError("The upload exceeds the 200 MB local limit.")
                fields = parse_multipart_form(
                    self.headers.get("Content-Type", ""),
                    self.rfile.read(length),
                )
                if project_operation == "explanations-refresh":
                    if fields.get("confirm", ("", b""))[1] != b"on":
                        raise ValueError("Confirm that saved local model files are trusted before recomputing explanations.")
                    self._send_json(200, project_store.explanation_timeline(project_id, refresh=True))
                    return
                if project_operation == "rename":
                    if "name" not in fields:
                        raise ValueError("Provide a project name.")
                    try:
                        name = fields["name"][1].decode("utf-8")
                    except UnicodeDecodeError as error:
                        raise ValueError("Project name has invalid encoding.") from error
                    self._send_json(200, project_store.rename_project(project_id, name))
                    return
                if project_operation == "archive":
                    if "archived" not in fields or fields["archived"][1] not in {b"true", b"false"}:
                        raise ValueError("Archived must be true or false.")
                    archived = fields["archived"][1] == b"true"
                    self._send_json(200, project_store.set_archived(project_id, archived))
                    return
                if project_operation == "delete":
                    if fields.get("confirm", ("", b""))[1] != b"delete":
                        raise ValueError("Confirm project deletion.")
                    self._send_json(200, project_store.delete_project(project_id))
                    return
                if project_operation == "restore":
                    self._send_json(200, project_store.restore_deleted_project(project_id))
                    return
                if project_operation == "import":
                    if fields.get("trusted", ("", b""))[1] != b"on":
                        raise ValueError("Confirm that the archive contains trusted model files.")
                    if "archive" not in fields:
                        raise ValueError("Choose a project backup ZIP.")
                    self._send_json(201, project_store.import_project(fields["archive"][1]))
                    return
                if project_operation == "baseline":
                    if "version" not in fields:
                        raise ValueError("Choose a baseline version.")
                    try:
                        version = int(fields["version"][1].decode("ascii"))
                    except (UnicodeDecodeError, ValueError) as error:
                        raise ValueError("Baseline version must be an integer.") from error
                    self._send_json(200, project_store.set_baseline(project_id, version))
                    return
                if project_operation == "note":
                    if "version" not in fields or "note" not in fields:
                        raise ValueError("Choose a version and provide its note.")
                    try:
                        version = int(fields["version"][1].decode("ascii"))
                        note = fields["note"][1].decode("utf-8")
                    except (UnicodeDecodeError, ValueError) as error:
                        raise ValueError("Version number or note has invalid encoding.") from error
                    self._send_json(200, project_store.set_version_note(project_id, version, note))
                    return
                if project_operation == "sample-review":
                    if not {"sample_id", "status", "note"} <= fields.keys():
                        raise ValueError("Choose a sample, status, and review note.")
                    try:
                        sample_id = fields["sample_id"][1].decode("utf-8")
                        status = fields["status"][1].decode("utf-8")
                        note = fields["note"][1].decode("utf-8")
                    except UnicodeDecodeError as error:
                        raise ValueError("Review fields have invalid encoding.") from error
                    self._send_json(200, project_store.set_sample_review(project_id, sample_id, status, note))
                    return
                if project_operation == "candidate-decisions":
                    if not {"status", "note"} <= fields.keys():
                        raise ValueError("Choose a decision and provide a note.")
                    try:
                        status = fields["status"][1].decode("utf-8")
                        note = fields["note"][1].decode("utf-8")
                    except UnicodeDecodeError as error:
                        raise ValueError("Decision fields have invalid encoding.") from error
                    self._send_json(200, project_store.record_candidate_decision(project_id, status, note))
                    return
                if project_operation == "create":
                    required = {"name", "task", "dataset", "manifest", "model"}
                    missing = sorted(required - fields.keys())
                    if missing:
                        raise ValueError("Missing project fields: " + ", ".join(missing))
                    if fields.get("trusted", ("", b""))[1] != b"on":
                        raise ValueError("Confirm that the local model files are trusted.")
                    history_keys = [key for key in fields if key.startswith("history_")]
                    if history_keys:
                        expected = {f"history_{number}" for number in range(1, len(history_keys) + 1)}
                        if set(history_keys) != expected:
                            raise ValueError("Historical models must have consecutive version positions.")
                    history_models = [fields[f"history_{number}"] for number in range(1, len(history_keys) + 1)]
                    result = project_store.create_project(
                        name=fields["name"][1].decode("utf-8"),
                        task=fields["task"][1].decode("utf-8"),
                        dataset=fields["dataset"],
                        manifest=fields["manifest"][1],
                        model=fields["model"],
                        images=fields.get("images"),
                        history_models=history_models,
                        explanation_method=fields.get("explanation_method", ("", b"auto"))[1].decode("utf-8"),
                    )
                    self._send_json(201, result)
                    return
                if project_operation == "version":
                    if fields.get("trusted", ("", b""))[1] != b"on":
                        raise ValueError("Confirm that the local model files are trusted.")
                    model_keys = [key for key in fields if key.startswith("model_")]
                    if model_keys:
                        expected = {f"model_{number}" for number in range(1, len(model_keys) + 1)}
                        if set(model_keys) != expected or "model" in fields:
                            raise ValueError("New models must have consecutive version positions.")
                        models = [fields[f"model_{number}"] for number in range(1, len(model_keys) + 1)]
                    elif "model" in fields:
                        models = [fields["model"]]
                    else:
                        raise ValueError("Upload at least one model for the new versions.")
                    self._send_json(201, project_store.add_versions(
                        project_id, models,
                        explanation_method=fields.get("explanation_method", ("", b"auto"))[1].decode("utf-8"),
                    ))
                    return
                required = {"dataset", "manifest"}
                if route in {CLASSIFICATION_COMPARE_ROUTE, CLASSIFICATION_EXPLANATION_ROUTE, REGRESSION_COMPARE_ROUTE}:
                    required.update({"model_v1", "model_v2"})
                if route == CLASSIFICATION_EXPLANATION_ROUTE:
                    required.add("sample_index")
                missing = sorted(required - fields.keys())
                if missing:
                    raise ValueError(
                        "Missing upload fields: " + ", ".join(missing)
                    )
                if route in {
                    CLASSIFICATION_OVERVIEW_ROUTE,
                    CLASSIFICATION_VALIDATE_ROUTE,
                    REGRESSION_OVERVIEW_ROUTE,
                    REGRESSION_VALIDATE_ROUTE,
                }:
                    model_fields = [
                        fields[name]
                        for name in sorted(fields)
                        if name.startswith("model_") and name[6:].isdigit()
                    ]
                    if route == CLASSIFICATION_VALIDATE_ROUTE:
                        operation = validate_upload_models
                    elif route == REGRESSION_VALIDATE_ROUTE:
                        operation = validate_regression_upload_models
                    elif route == REGRESSION_OVERVIEW_ROUTE:
                        operation = summarize_regression_upload_models
                    else:
                        operation = summarize_upload_models
                    result = operation(
                        models=model_fields,
                        dataset=fields["dataset"],
                        manifest=fields["manifest"][1],
                    )
                elif route == CLASSIFICATION_EXPLANATION_ROUTE:
                    try:
                        sample_index = int(fields["sample_index"][1].decode("ascii"))
                    except (UnicodeDecodeError, ValueError) as error:
                        raise ValueError("sample_index must be an integer.") from error
                    result = explain_upload_sample(
                        model_v1=fields["model_v1"],
                        model_v2=fields["model_v2"],
                        dataset=fields["dataset"],
                        manifest=fields["manifest"][1],
                        sample_index=sample_index,
                    )
                elif route == CLASSIFICATION_COMPARE_ROUTE:
                    image_field = fields.get("images")
                    if image_field is not None and not image_field[1]:
                        image_field = None
                    result = compare_upload_payloads(
                        model_v1=fields["model_v1"],
                        model_v2=fields["model_v2"],
                        dataset=fields["dataset"],
                        manifest=fields["manifest"][1],
                        images=image_field,
                    )
                else:
                    result = compare_regression_upload_payloads(
                        model_v1=fields["model_v1"],
                        model_v2=fields["model_v2"],
                        dataset=fields["dataset"],
                        manifest=fields["manifest"][1],
                    )
                self._send_json(200, result)
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
            except Exception:
                self._send_json(
                    500,
                    {"error": "The local comparison failed unexpectedly."},
                )

        def do_GET(self):  # noqa: N802 - inherited HTTP method name
            parsed = urlparse(self.path)
            route = parsed.path
            if route == PROJECTS_ROUTE:
                self._send_json(200, {"projects": project_store.list_projects()})
                return
            if route == PROJECTS_ROUTE + "/deleted":
                try:
                    self._send_json(200, {"projects": project_store.list_deleted_projects()})
                except (OSError, ValueError) as error:
                    self._send_json(400, {"error": str(error)})
                return
            if route == PROJECTS_ROUTE + "/overview":
                try:
                    self._send_json(200, {"projects": project_store.portfolio_overview()})
                except (OSError, ValueError) as error:
                    self._send_json(400, {"error": str(error)})
                return
            if route == PROJECTS_ROUTE + "/review-board":
                try:
                    self._send_json(200, {"projects": project_store.review_board()})
                except (OSError, ValueError) as error:
                    self._send_json(400, {"error": str(error)})
                return
            if route == PROJECTS_ROUTE + "/audit":
                try:
                    self._send_json(200, project_store.audit_projects())
                except (OSError, ValueError) as error:
                    self._send_json(400, {"error": str(error)})
                return
            segments = route.strip("/").split("/")
            if len(segments) >= 3 and segments[:2] == ["api", "projects"]:
                try:
                    if len(segments) == 3:
                        result = project_store.get_project(segments[2])
                    elif len(segments) == 4 and segments[3] == "audit":
                        result = project_store.audit_project(segments[2])
                    elif len(segments) == 4 and segments[3] == "compare":
                        requested = parse_qs(parsed.query).get("version", [None])[0]
                        result = project_store.compare(segments[2], int(requested) if requested else None)
                    elif len(segments) == 4 and segments[3] == "candidate-check":
                        result = project_store.candidate_check(segments[2])
                    elif len(segments) == 4 and segments[3] == "candidate-decisions":
                        result = project_store.candidate_decisions(segments[2])
                    elif len(segments) == 4 and segments[3] == "decision-timeline":
                        result = project_store.decision_timeline(segments[2])
                    elif len(segments) == 4 and segments[3] == "decision-history.json":
                        payload = project_store.export_candidate_decisions_json(segments[2])
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-decisions.json"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "explanations":
                        result = project_store.explanation_timeline(segments[2])
                    elif len(segments) == 4 and segments[3] == "explanation-review":
                        parameters = parse_qs(parsed.query)
                        reference = parameters.get("reference", [None])[0]
                        target = parameters.get("target", [None])[0]
                        method = parameters.get("method", [None])[0]
                        if reference is None or target is None or method is None:
                            raise ValueError("Choose a reference version, target version, and explanation method.")
                        result = project_store.explanation_review(segments[2], int(reference), int(target), method)
                    elif len(segments) == 4 and segments[3] == "pair":
                        parameters = parse_qs(parsed.query)
                        earlier = parameters.get("against", [None])[0]
                        if earlier is None:
                            raise ValueError("Choose an earlier version to inspect.")
                        requested = parameters.get("version", [None])[0]
                        result = project_store.compare_pair(
                            segments[2], int(earlier), int(requested) if requested else None,
                            status=parameters.get("status", [None])[0],
                            class_label=parameters.get("class", [None])[0],
                            target_slice=parameters.get("target_slice", [None])[0],
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [100])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "review":
                        parameters = parse_qs(parsed.query)
                        result = project_store.review_cases(
                            segments[2], category=parameters.get("category", [None])[0],
                            class_label=parameters.get("class", [None])[0],
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [50])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "cohorts":
                        parameters = parse_qs(parsed.query)
                        result = project_store.cohort_insights(
                            segments[2], class_label=parameters.get("class", [None])[0],
                            status=parameters.get("status", [None])[0],
                            pattern=parameters.get("pattern", [None])[0],
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [50])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "frontier":
                        parameters = parse_qs(parsed.query)
                        result = project_store.history_frontier(
                            segments[2], category=parameters.get("category", [None])[0],
                            class_label=parameters.get("class", [None])[0],
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [50])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "matrix":
                        parameters = parse_qs(parsed.query)
                        requested = parameters.get("start", [None])[0]
                        result = project_store.version_matrix(
                            segments[2], start=int(requested) if requested else None,
                            limit=int(parameters.get("limit", [20])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "consensus":
                        parameters = parse_qs(parsed.query)
                        differs = parameters.get("latest_differs", ["0"])[0]
                        if differs not in {"0", "1"}:
                            raise ValueError("Latest-versus-consensus filter must be 0 or 1.")
                        result = project_store.prediction_consensus(
                            segments[2], status=parameters.get("status", [None])[0],
                            class_label=parameters.get("class", [None])[0], latest_differs=differs == "1",
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [50])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "sample-reviews":
                        parameters = parse_qs(parsed.query)
                        changed = parameters.get("changed", ["0"])[0]
                        if changed not in {"0", "1"}:
                            raise ValueError("Changed-since-review filter must be 0 or 1.")
                        result = project_store.sample_reviews(
                            segments[2], status=parameters.get("status", [None])[0],
                            search=parameters.get("search", [""])[0],
                            changed=changed == "1",
                            offset=int(parameters.get("offset", [0])[0]),
                            limit=int(parameters.get("limit", [50])[0]),
                        )
                    elif len(segments) == 4 and segments[3] == "sample":
                        sample_id = parse_qs(parsed.query).get("sample_id", [None])[0]
                        if sample_id is None:
                            raise ValueError("Choose a sample ID to inspect.")
                        result = project_store.sample_history(segments[2], sample_id)
                    elif len(segments) == 4 and segments[3] == "image":
                        sample_id = parse_qs(parsed.query).get("sample_id", [None])[0]
                        if sample_id is None:
                            raise ValueError("Choose a sample image to inspect.")
                        media_type, payload = project_store.get_sample_image(segments[2], sample_id)
                        self.send_response(200)
                        self.send_header("Content-Type", media_type)
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "export":
                        payload = project_store.export_project(segments[2])
                        self.send_response(200)
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}.zip"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "review.csv":
                        parameters = parse_qs(parsed.query)
                        payload = project_store.export_review_csv(
                            segments[2], category=parameters.get("category", [None])[0],
                            class_label=parameters.get("class", [None])[0],
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-review.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "cohorts.csv":
                        parameters = parse_qs(parsed.query)
                        payload = project_store.export_cohort_csv(
                            segments[2], class_label=parameters.get("class", [None])[0],
                            status=parameters.get("status", [None])[0],
                            pattern=parameters.get("pattern", [None])[0],
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-cohorts.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "frontier.csv":
                        parameters = parse_qs(parsed.query)
                        payload = project_store.export_history_frontier_csv(
                            segments[2], category=parameters.get("category", [None])[0],
                            class_label=parameters.get("class", [None])[0],
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-frontier.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] in {"matrix.csv", "class-matrix.csv"}:
                        parameters = parse_qs(parsed.query)
                        requested = parameters.get("start", [None])[0]
                        options = {"start": int(requested) if requested else None,
                                   "limit": int(parameters.get("limit", [20])[0])}
                        class_matrix = segments[3] == "class-matrix.csv"
                        payload = (project_store.export_version_class_matrix_csv(segments[2], **options)
                                   if class_matrix else project_store.export_version_matrix_csv(segments[2], **options))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        suffix = "class-matrix" if class_matrix else "matrix"
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-{suffix}.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "consensus.csv":
                        parameters = parse_qs(parsed.query)
                        differs = parameters.get("latest_differs", ["0"])[0]
                        if differs not in {"0", "1"}:
                            raise ValueError("Latest-versus-consensus filter must be 0 or 1.")
                        payload = project_store.export_prediction_consensus_csv(
                            segments[2], status=parameters.get("status", [None])[0],
                            class_label=parameters.get("class", [None])[0], latest_differs=differs == "1",
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-consensus.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    elif len(segments) == 4 and segments[3] == "sample-reviews.csv":
                        parameters = parse_qs(parsed.query)
                        changed = parameters.get("changed", ["0"])[0]
                        if changed not in {"0", "1"}:
                            raise ValueError("Changed-since-review filter must be 0 or 1.")
                        payload = project_store.export_sample_reviews_csv(
                            segments[2], status=parameters.get("status", [None])[0],
                            search=parameters.get("search", [""])[0],
                            changed=changed == "1",
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv; charset=utf-8")
                        self.send_header("Content-Disposition", f'attachment; filename="project-{segments[2][:8]}-sample-reviews.csv"')
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    else:
                        self._send_json(404, {"error": "Unknown API route."})
                        return
                    self._send_json(200, result)
                except ValueError as error:
                    self._send_json(400, {"error": str(error)})
                return
            if route == REPORT_ROUTE:
                payload = report_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            if route == BENCHMARK_ROUTE:
                reports = [
                    json.loads(path.read_text(encoding="utf-8"))
                    for path in benchmark_paths
                ]
                payload = json.dumps(
                    {"benchmarks": reports}, ensure_ascii=False
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            if route == PORTFOLIO_ROUTE and portfolio_path is not None:
                payload = portfolio_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            if route == ROBUSTNESS_ROUTE and robustness_path is not None:
                payload = robustness_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_GET()

    return DashboardRequestHandler


def serve_dashboard(
    *,
    report_path: str | Path,
    dashboard_dir: str | Path,
    benchmark_paths: list[str | Path] | tuple[str | Path, ...] = (),
    portfolio_path: str | Path | None = None,
    robustness_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    projects_dir: str | Path | None = None,
) -> None:
    """Serve the dashboard and expose the selected report at a fixed route."""
    report = validate_report_file(report_path)
    benchmarks = validate_benchmark_files(benchmark_paths)
    portfolio = validate_portfolio_file(portfolio_path)
    robustness = validate_robustness_file(robustness_path)
    dashboard = Path(dashboard_dir).resolve()
    if not (dashboard / "index.html").is_file():
        raise FileNotFoundError(f"Dashboard directory is invalid: {dashboard}")
    handler = partial(
        _handler_class(
            report, benchmarks, portfolio, robustness,
            ProjectStore(projects_dir or dashboard.parent / "artifacts" / "projects"),
        ),
        directory=str(dashboard),
    )
    try:
        server = ThreadingHTTPServer((host, port), handler)
    except OSError as error:
        raise RuntimeError(
            f"Could not start dashboard at http://{host}:{port}: {error}"
        ) from error
    print(f"Dashboard: http://{host}:{port}", flush=True)
    print(f"Serving report: {report}", flush=True)
    if benchmarks:
        print(f"Serving benchmark reports: {len(benchmarks)}", flush=True)
    if portfolio is not None:
        print(f"Serving cross-dataset report: {portfolio}", flush=True)
    if robustness is not None:
        print(f"Serving split-robustness report: {robustness}", flush=True)
    print("Press Control+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.", flush=True)
    finally:
        server.server_close()
