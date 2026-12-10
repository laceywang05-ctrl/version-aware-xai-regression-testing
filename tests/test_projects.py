import json
import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from xai_regression.projects import ProjectStore, _compare_explanation_rankings, _display_image_map, _holm_p_values, _paired_evidence, _regression_permutation_summary, _review_rows, _saved_actual_matches, _slice_diagnostics, _small_image_map, _target_slice_groups
from xai_regression.server import _handler_class


def model_bytes(model):
    output = BytesIO()
    joblib.dump(model, output)
    return output.getvalue()


class ProjectStoreTests(unittest.TestCase):
    def test_saved_regression_labels_allow_only_float_rounding_differences(self):
        self.assertTrue(_saved_actual_matches(1.23456789012345, 1.23456789012346, "regression"))
        self.assertFalse(_saved_actual_matches(1.2345, 1.2355, "regression"))
        self.assertFalse(_saved_actual_matches("1.0", 1.0, "regression"))
        self.assertFalse(_saved_actual_matches(float("nan"), 1.0, "regression"))
        self.assertFalse(_saved_actual_matches("1", "1.0", "classification"))

    def test_paired_evidence_uses_aligned_saved_rows(self):
        old = [{"sample_id": str(i), "actual": i % 2, "prediction": 0} for i in range(8)]
        new = [{**row, "prediction": row["actual"]} for row in old]
        evidence = _paired_evidence("classification", old, new)
        self.assertEqual((evidence["improved"], evidence["regressed"], evidence["discordant"]), (4, 0, 4))
        self.assertEqual(evidence["metric_change"], 0.5)
        self.assertEqual(evidence["p_value"], 0.125)
        self.assertLessEqual(evidence["ci_lower"], 0.5)
        self.assertGreaterEqual(evidence["ci_upper"], 0.5)
        self.assertEqual(evidence, _paired_evidence("classification", old, new))
        self.assertEqual(_paired_evidence("classification", old, old)["p_value"], 1.0)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            _paired_evidence("classification", old, list(reversed(new)))

    def test_regression_paired_evidence_and_holm_correction(self):
        old = [{"sample_id": str(i), "actual": 0.0, "prediction": value} for i, value in enumerate([4.0, 4.0, 4.0, 4.0])]
        new = [{**row, "prediction": value} for row, value in zip(old, [2.0, 3.0, 5.0, 4.0])]
        evidence = _paired_evidence("regression", old, new)
        self.assertEqual(evidence["test"], "two_sided_sign")
        self.assertEqual((evidence["improved"], evidence["regressed"], evidence["discordant"]), (2, 1, 3))
        self.assertEqual(evidence["metric_change"], -0.5)
        self.assertEqual(evidence["p_value"], 1.0)
        self.assertEqual(_holm_p_values([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(_holm_p_values([]), [])

    def test_target_ranges_keep_ties_together_and_class_slices_adjust_p(self):
        regression = [{"sample_id": str(i), "actual": actual, "prediction": actual}
                      for i, actual in enumerate([0, 0, 0, 1, 1, 2])]
        groups = _target_slice_groups(regression)
        self.assertEqual([(item["id"], len(item["indices"])) for item in groups],
                         [("low", 3), ("middle", 2), ("high", 1)])
        self.assertEqual(sum(len(item["indices"]) for item in groups), len(regression))
        self.assertEqual(len(_target_slice_groups([{**row, "actual": 1} for row in regression])), 1)
        old = [{"sample_id": str(i), "actual": i % 2, "prediction": 0} for i in range(8)]
        new = [{**row, "prediction": row["actual"]} for row in old]
        by_class = {item["id"]: item for item in _slice_diagnostics("classification", old, new)}
        self.assertEqual((by_class["1"]["improved"], by_class["1"]["regressed"]), (4, 0))
        self.assertEqual(by_class["1"]["change"], 1.0)
        self.assertEqual(by_class["1"]["p_value"], 0.125)
        self.assertEqual(by_class["1"]["holm_p"], 0.25)
        self.assertEqual(by_class["0"]["change"], 0.0)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root)
        self.frame = pd.DataFrame({"sample_id": [f"case-{i}" for i in range(8)], "x": [0, 0, 0, 0, 1, 1, 1, 1], "target": [0, 0, 0, 0, 1, 1, 1, 1]})
        self.features = self.frame[["x"]]
        self.labels = self.frame["target"]
        self.dataset = ("samples.csv", self.frame.to_csv(index=False).encode())
        self.manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "trusted_model_files": True}).encode()

    def test_evidence_audit_detects_tampering_and_marks_legacy_projects(self):
        model = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Audit", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("baseline.joblib", model_bytes(model)))
        project_id = project["id"]
        directory = self.store._directory(project_id)
        with patch("joblib.load", side_effect=AssertionError("Audit must not load models")):
            report = self.store.audit_project(project_id)
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["dataset_profile"]["samples"], 8)
        self.assertEqual(report["dataset_profile"]["classes"], [{"label": "0", "count": 4}, {"label": "1", "count": 4}])

        snapshot = directory / "v1_predictions.json"
        original = snapshot.read_bytes()
        altered = json.loads(original)
        altered["rows"][0]["prediction"] = "1"
        altered["rows"][1]["prediction"] = "1"
        snapshot.write_text(json.dumps(altered))
        report = self.store.audit_project(project_id)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("prediction" in check["item"] and check["status"] == "failed" for check in report["checks"]))
        snapshot.write_bytes(original)

        saved = json.loads((directory / "project.json").read_text())
        saved.pop("manifest_sha256")
        saved["versions"][0].pop("prediction_sha256")
        (directory / "project.json").write_text(json.dumps(saved))
        self.assertEqual(self.store.audit_project(project_id)["status"], "limited")

    def test_evidence_audit_route_and_backup_integrity(self):
        model = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Audit", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("baseline.joblib", model_bytes(model)))
        project_id = project["id"]
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project_id}/audit"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["status"], "verified")

        backup = self.store.export_project(project_id)
        with ZipFile(BytesIO(backup)) as source:
            members = {name: source.read(name) for name in source.namelist()}
        altered = json.loads(members["v1_predictions.json"])
        altered["rows"][0]["prediction"] = "1"
        members["v1_predictions.json"] = json.dumps(altered).encode()
        output = BytesIO()
        with ZipFile(output, "w") as archive:
            for name, payload in members.items():
                archive.writestr(name, payload)
        with self.assertRaisesRegex(ValueError, "prediction SHA-256"):
            self.store.import_project(output.getvalue())

    def test_cross_project_audit_isolates_damage_and_checks_human_records(self):
        model = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        make_project = lambda name: self.store.create_project(name=name, task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("baseline.joblib", model_bytes(model)))
        healthy = make_project("Healthy")
        reviewed = make_project("Reviewed")
        self.store.set_sample_review(reviewed["id"], "case-0", "needs_review", "Inspect this case")
        damaged = make_project("Damaged")
        (self.root / damaged["id"] / "review_notes.json").write_text('{"case-0": {"status": "invalid"}}')
        (self.root / damaged["id"] / "candidate_decisions.json").write_text("not json")
        unreadable = make_project("Unreadable")
        (self.root / unreadable["id"] / "project.json").write_text("not json")
        legacy = make_project("Legacy")
        legacy_path = self.root / legacy["id"] / "project.json"
        legacy_metadata = json.loads(legacy_path.read_text())
        legacy_metadata.pop("manifest_sha256")
        legacy_path.write_text(json.dumps(legacy_metadata))

        with patch("joblib.load", side_effect=AssertionError("Audit must not execute models")):
            report = self.store.audit_projects()
        self.assertEqual(report["summary"], {"total": 5, "failed": 2, "limited": 1, "verified": 2})
        by_id = {project["id"]: project for project in report["projects"]}
        self.assertEqual(by_id[healthy["id"]]["status"], "verified")
        self.assertEqual(by_id[reviewed["id"]]["status"], "verified")
        self.assertEqual(by_id[legacy["id"]]["status"], "limited")
        self.assertEqual(by_id[damaged["id"]]["failed_count"], 2)
        self.assertEqual({issue["item"] for issue in by_id[damaged["id"]]["problems"]},
                         {"Human sample reviews", "Human candidate decisions"})
        self.assertIsNone(by_id[unreadable["id"]]["task"])
        self.assertEqual(by_id[unreadable["id"]]["problems"][0]["item"], "Project metadata")
        self.assertEqual(report["projects"][0]["status"], "failed")

        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = "/api/projects/audit"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["summary"], report["summary"])

    def test_review_board_summarizes_saved_candidates_without_loading_models(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        classification = self.store.create_project(name="Digits", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(classification["id"], ("v2.joblib", model_bytes(tree)))
        self.store.set_sample_review(classification["id"], "case-0", "needs_review", "Inspect case")

        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [0, 1, 2], "target": [0.0, 4.0, 8.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
            "feature_columns": ["x"], "trusted_model_files": True}).encode()
        zero = DummyRegressor(strategy="constant", constant=0.0).fit(frame[["x"]], frame["target"])
        four = DummyRegressor(strategy="constant", constant=4.0).fit(frame[["x"]], frame["target"])
        regression = self.store.create_project(name="Numeric", task="regression",
            dataset=("numeric.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("zero.joblib", model_bytes(zero)))
        self.store.add_version(regression["id"], ("four.joblib", model_bytes(four)))
        single = self.store.create_project(name="New", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))

        from unittest.mock import patch
        with patch("joblib.load", side_effect=AssertionError("Models must not be loaded")):
            rows = {item["id"]: item for item in ProjectStore(self.root).review_board()}
        self.assertEqual(set(rows), {classification["id"], regression["id"], single["id"]})
        self.assertEqual(rows[classification["id"]]["candidate"]["improved"], 4)
        self.assertEqual(rows[classification["id"]]["candidate"]["regressed"], 0)
        self.assertEqual(rows[classification["id"]]["open_reviews"], 1)
        self.assertEqual(rows[classification["id"]]["candidate"]["previous_version"], 1)
        self.assertEqual(rows[regression["id"]]["candidate"]["improved"], 2)
        self.assertEqual(rows[regression["id"]]["metric_name"], "mae")
        self.assertIsNone(rows[single["id"]]["candidate"])
        self.assertIsNone(rows[single["id"]]["error"])

        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = "/api/projects/review-board"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(len(json.loads(route.wfile.getvalue())["projects"]), 3)

    def test_review_board_isolates_damaged_evidence_and_archived_projects(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Damaged", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(dummy)))
        (self.root / project["id"] / "v2_predictions.json").write_text("{broken", encoding="utf-8")
        other = self.store.create_project(name="Archived", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.set_archived(other["id"], True)
        rows = {item["id"]: item for item in self.store.review_board()}
        self.assertIsNotNone(rows[project["id"]]["error"])
        self.assertTrue(rows[project["id"]]["needs_attention"])
        self.assertIsNone(rows[project["id"]]["candidate"])
        self.assertTrue(rows[other["id"]]["archived"])
        self.assertFalse(rows[other["id"]]["needs_attention"])

    def test_project_lifecycle_persists_and_archived_projects_keep_evidence(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        project_id = project["id"]
        self.assertFalse(self.store.portfolio_overview()[0]["archived"])
        with self.assertRaisesRegex(ValueError, "Project name"):
            self.store.rename_project(project_id, "   ")
        with self.assertRaisesRegex(ValueError, "Archived must"):
            self.store.set_archived(project_id, "true")
        self.store.rename_project(project_id, "Melissa study")
        self.store.add_version(project_id, ("v2.joblib", model_bytes(tree)))
        self.store.set_sample_review(project_id, "case-1", "needs_review", "Check baseline case")
        self.store.record_candidate_decision(project_id, "approved", "Reviewed this saved candidate")
        overview = ProjectStore(self.root).portfolio_overview()[0]
        self.assertEqual(overview["name"], "Melissa study")
        self.assertEqual(overview["open_reviews"], 1)
        self.assertTrue(overview["needs_attention"])
        self.assertTrue(overview["decision"]["current"])
        self.store.set_archived(project_id, True)
        reopened = ProjectStore(self.root)
        self.assertTrue(reopened.get_project(project_id)["archived"])
        self.assertFalse(reopened.portfolio_overview()[0]["needs_attention"])
        self.assertTrue(reopened.portfolio_overview()[0]["decision"]["current"])
        self.assertEqual(len(reopened.compare(project_id)["project"]["versions"]), 2)
        with self.assertRaisesRegex(ValueError, "Restore this archived project"):
            reopened.add_version(project_id, ("v3.joblib", model_bytes(tree)))
        self.assertEqual(len(reopened.get_project(project_id)["versions"]), 2)
        archive = reopened.export_project(project_id)
        restored = reopened.import_project(archive)
        self.assertTrue(restored["archived"])
        reopened.set_archived(project_id, False)
        self.assertFalse(reopened.get_project(project_id)["archived"])
        self.assertIsNone(reopened.get_project(project_id)["archived_at"])
        reopened.add_version(project_id, ("v3.joblib", model_bytes(tree)))
        self.assertEqual(len(reopened.get_project(project_id)["versions"]), 3)

    def test_deleted_project_is_hidden_and_can_be_restored_with_all_files(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Recoverable", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        project_id = project["id"]
        original_files = {path.name for path in (self.root / project_id).iterdir()}
        self.store.delete_project(project_id)
        self.assertFalse(any(item["id"] == project_id for item in self.store.list_projects()))
        self.assertEqual(self.store.list_deleted_projects()[0]["id"], project_id)
        self.assertEqual({path.name for path in (self.root / ".trash" / project_id).iterdir()}, original_files)
        with self.assertRaisesRegex(ValueError, "Project not found"):
            self.store.get_project(project_id)
        restored = self.store.restore_deleted_project(project_id)
        self.assertEqual(restored["id"], project_id)
        self.assertEqual({path.name for path in (self.root / project_id).iterdir()}, original_files)
        self.assertFalse(self.store.list_deleted_projects())

    def test_delete_and_restore_routes_keep_saved_evidence(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Routes", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        for operation, field, value in [("delete", "confirm", "delete"), ("restore", "restore", "true")]:
            boundary = "delete-test"
            payload = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n'
                       f'{value}\r\n--{boundary}--\r\n').encode()
            route = handler_type.__new__(handler_type)
            route.path = f"/api/projects/{project['id']}/{operation}"
            route.headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(payload))}
            route.rfile = BytesIO(payload)
            route.wfile = BytesIO()
            route.send_response = MagicMock()
            route.send_header = MagicMock()
            route.end_headers = MagicMock()
            route.do_POST()
            route.send_response.assert_called_once_with(200)
        self.assertEqual(self.store.get_project(project["id"])["name"], "Routes")

    def test_project_lifecycle_routes(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Original", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        for operation, field, value, expected in [("rename", "name", "New name", "New name"),
                                                    ("archive", "archived", "true", True)]:
            boundary = "lifecycle-test"
            payload = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n"
                       f"{value}\r\n--{boundary}--\r\n").encode()
            route = handler_type.__new__(handler_type)
            route.path = f"/api/projects/{project['id']}/{operation}"
            route.headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(payload))}
            route.rfile = BytesIO(payload)
            route.wfile = BytesIO()
            route.send_response = MagicMock()
            route.send_header = MagicMock()
            route.end_headers = MagicMock()
            route.do_POST()
            route.send_response.assert_called_once_with(200)
            self.assertEqual(json.loads(route.wfile.getvalue())["name" if operation == "rename" else "archived"], expected)

    def test_portfolio_overview_keeps_projects_metrics_and_decisions_separate(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        classification = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(classification["id"], ("v2.joblib", model_bytes(tree)))
        self.store.record_candidate_decision(classification["id"], "approved", "Reviewed the new model")

        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [0, 1, 2], "target": [0.0, 4.0, 8.0]})
        features, labels = frame[["x"]], frame["target"]
        regression_manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
            "feature_columns": ["x"], "trusted_model_files": True}).encode()
        zero = DummyRegressor(strategy="constant", constant=0.0).fit(features, labels)
        four = DummyRegressor(strategy="constant", constant=4.0).fit(features, labels)
        regression = self.store.create_project(name="Numeric", task="regression",
            dataset=("regression.csv", frame.to_csv(index=False).encode()), manifest=regression_manifest,
            model=("zero.joblib", model_bytes(zero)))
        self.store.add_version(regression["id"], ("four.joblib", model_bytes(four)))

        rows = {item["id"]: item for item in ProjectStore(self.root).portfolio_overview()}
        self.assertEqual(set(rows), {classification["id"], regression["id"]})
        self.assertEqual(rows[classification["id"]]["metric_name"], "accuracy")
        self.assertEqual(rows[classification["id"]]["metric_change"], 0.5)
        self.assertEqual(rows[classification["id"]]["decision"]["status"], "approved")
        self.assertTrue(rows[classification["id"]]["decision"]["current"])
        self.assertEqual(rows[regression["id"]]["metric_name"], "mae")
        self.assertAlmostEqual(rows[regression["id"]]["metric_change"], -4 / 3)
        self.assertTrue(rows[regression["id"]]["improved"])
        self.assertIsNone(rows[regression["id"]]["decision"])
        self.assertEqual(len(rows[classification["id"]]["metric_history"]), 2)

        self.store.set_sample_review(classification["id"], "case-4", "needs_review", "Review again")
        stale = {item["id"]: item for item in self.store.portfolio_overview()}
        self.assertFalse(stale[classification["id"]]["decision"]["current"])

        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = "/api/projects/overview"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(len(json.loads(route.wfile.getvalue())["projects"]), 2)

        decision_file = self.root / regression["id"] / "candidate_decisions.json"
        decision_file.write_text("invalid json", encoding="utf-8")
        resilient = {item["id"]: item for item in self.store.portfolio_overview()}
        self.assertEqual(len(resilient), 2)
        self.assertTrue(resilient[regression["id"]]["decision_error"])
        self.assertFalse(resilient[classification["id"]]["decision_error"])

    def test_create_add_and_compare_survive_restart(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset, manifest=self.manifest, model=("baseline.joblib", model_bytes(baseline)))
        self.assertEqual(project["versions"][0]["metrics"]["accuracy"], 0.5)
        updated = self.store.add_version(project["id"], ("tree.joblib", model_bytes(candidate)))
        self.assertEqual(updated["versions"][1]["metrics"]["accuracy"], 1.0)
        reopened = ProjectStore(self.root)
        self.assertEqual(len(reopened.list_projects()), 1)
        result = reopened.compare(project["id"])
        self.assertEqual(result["target_version"], 2)
        self.assertEqual(result["class_trends"]["1"][0]["accuracy"], 0.0)
        self.assertEqual(result["class_trends"]["1"][1]["accuracy"], 1.0)
        self.assertEqual(result["comparisons"][0]["improved"], 4)
        self.assertEqual(result["comparisons"][0]["regressed"], 0)
        self.assertEqual(len(result["sample_changes"]), 4)
        self.assertEqual(result["sample_changes"][0]["sample_id"], "case-4")
        self.assertEqual(result["persistent_failure_total"], 0)
        self.assertEqual(result["review_queue"]["counts"]["improved"], 4)
        self.assertEqual(result["review_queue"]["counts"]["regressed"], 0)

    def test_candidate_check_uses_saved_baseline_reviews_and_latest_predictions(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Candidate", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        with self.assertRaisesRegex(ValueError, "second version"):
            self.store.candidate_check(project["id"])
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.set_sample_review(project["id"], "case-4", "resolved", "Checked V2")
        self.store.set_sample_review(project["id"], "case-5", "needs_review", "Check class 1")
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        self.store.set_baseline(project["id"], 2)
        result = ProjectStore(self.root).candidate_check(project["id"])
        self.assertEqual((result["baseline"]["number"], result["candidate"]["number"]), (2, 3))
        self.assertEqual(result["metric"]["change"], -0.5)
        self.assertEqual((result["samples"]["improved"], result["samples"]["regressed"]), (0, 4))
        self.assertEqual(result["paired_evidence"]["p_value"], 0.125)
        self.assertEqual(result["paired_evidence"]["metric_change"], result["metric"]["change"])
        self.assertEqual({item["id"] for item in result["slices"]}, {"0", "1"})
        self.assertEqual(result["classes"][0]["label"], "1")
        self.assertEqual(result["classes"][0]["change"], -1.0)
        self.assertEqual(result["reviews"]["unresolved_count"], 1)
        self.assertEqual(result["reviews"]["changed_count"], 2)
        self.assertEqual(result["samples"]["regression_examples"][0]["sample_id"], "case-4")
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project['id']}/candidate-check"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["samples"]["regressed"], 4)

    def test_candidate_check_regression_uses_absolute_errors(self):
        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [0, 1, 2], "target": [0.0, 4.0, 8.0]})
        features = frame[["x"]]
        labels = frame["target"]
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["x"], "trusted_model_files": True}).encode()
        zero = DummyRegressor(strategy="constant", constant=0.0).fit(features, labels)
        four = DummyRegressor(strategy="constant", constant=4.0).fit(features, labels)
        project = self.store.create_project(name="Regression check", task="regression",
            dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("zero.joblib", model_bytes(zero)))
        self.store.add_version(project["id"], ("four.joblib", model_bytes(four)))
        result = self.store.candidate_check(project["id"])
        self.assertAlmostEqual(result["metric"]["change"], -4 / 3)
        self.assertTrue(result["metric"]["favors_candidate"])
        self.assertEqual((result["samples"]["improved"], result["samples"]["regressed"], result["samples"]["unchanged"]), (2, 1, 0))
        self.assertAlmostEqual(result["paired_evidence"]["metric_change"], result["metric"]["change"])
        self.assertEqual({item["id"] for item in result["slices"]}, {"low", "middle", "high"})
        self.assertEqual(result["samples"]["regression_examples"][0]["sample_id"], "a")
        self.assertEqual(result["classes"], [])

    def test_candidate_decisions_persist_and_detect_changed_evidence(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Review decision", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        with self.assertRaisesRegex(ValueError, "second version"):
            self.store.candidate_decisions(project["id"])
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        with self.assertRaisesRegex(ValueError, "1–500"):
            self.store.record_candidate_decision(project["id"], "approved", " ")
        with self.assertRaisesRegex(ValueError, "valid candidate"):
            self.store.record_candidate_decision(project["id"], "automatic", "Good")
        saved = self.store.record_candidate_decision(project["id"], "approved", "Checked all four improvements")
        self.assertTrue(saved["latest"]["current"])
        self.assertEqual(saved["latest"]["improved"], 4)
        self.assertEqual(saved["latest"]["candidate_version"], 2)
        self.store.set_sample_review(project["id"], "case-4", "needs_review", "Check this case")
        stale = ProjectStore(self.root).candidate_decisions(project["id"])
        self.assertFalse(stale["latest"]["current"])
        self.assertEqual(stale["total"], 1)
        refreshed = self.store.record_candidate_decision(project["id"], "needs_work", "Investigate case-4")
        self.assertTrue(refreshed["latest"]["current"])
        self.assertEqual(refreshed["latest"]["unresolved_reviews"], 1)
        self.assertEqual(refreshed["history"][1]["status"], "approved")
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        self.assertFalse(self.store.candidate_decisions(project["id"])["latest"]["current"])
        self.store.set_baseline(project["id"], 2)
        latest = self.store.record_candidate_decision(project["id"], "deferred", "Wait for class review")
        self.assertEqual((latest["latest"]["baseline_version"], latest["latest"]["candidate_version"]), (2, 3))
        self.assertTrue(latest["latest"]["current"])

    def test_candidate_decisions_survive_project_backup_and_route(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Backup decision", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.record_candidate_decision(project["id"], "approved", "Reviewed fixed test set")
        archive = self.store.export_project(project["id"])
        with ZipFile(BytesIO(archive)) as zipped:
            self.assertIn("candidate_decisions.json", zipped.namelist())
        restored = self.store.import_project(archive)
        self.assertTrue(self.store.candidate_decisions(restored["id"])["latest"]["current"])
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project['id']}/candidate-decisions"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["latest"]["status"], "approved")
        boundary = "candidate-decision-test"
        payload = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"status\"\r\n\r\n"
                   f"needs_work\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"note\"\r\n\r\n"
                   f"Recheck difficult cases\r\n--{boundary}--\r\n").encode()
        post = handler_type.__new__(handler_type)
        post.path = f"/api/projects/{project['id']}/candidate-decisions"
        post.headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(payload))}
        post.rfile = BytesIO(payload)
        post.wfile = BytesIO()
        post.send_response = MagicMock()
        post.send_header = MagicMock()
        post.end_headers = MagicMock()
        post.do_POST()
        post.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(post.wfile.getvalue())["latest"]["status"], "needs_work")

    def test_decision_timeline_finds_last_valid_approved_reference(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Decision timeline", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.record_candidate_decision(project["id"], "approved", "V2 reviewed")
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        self.store.record_candidate_decision(project["id"], "deferred", "V3 needs more evidence")
        timeline = ProjectStore(self.root).decision_timeline(project["id"])
        self.assertEqual([row["status"] for row in timeline["versions"]], [None, "approved", "deferred"])
        self.assertEqual(timeline["last_approved_reference"]["version"], 2)
        self.assertTrue(timeline["versions"][1]["evidence_current"])
        self.assertEqual(timeline["total_decisions"], 2)
        exported = json.loads(self.store.export_candidate_decisions_json(project["id"]))
        self.assertEqual(len(exported["decisions"]), 2)
        self.assertEqual(exported["decisions"][0]["note"], "V2 reviewed")
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project['id']}/decision-timeline"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        self.assertEqual(json.loads(route.wfile.getvalue())["last_approved_reference"]["version"], 2)
        download = handler_type.__new__(handler_type)
        download.path = f"/api/projects/{project['id']}/decision-history.json"
        download.wfile = BytesIO()
        download.send_response = MagicMock()
        download.send_header = MagicMock()
        download.end_headers = MagicMock()
        download.do_GET()
        download.send_response.assert_called_once_with(200)
        self.assertEqual(len(json.loads(download.wfile.getvalue())["decisions"]), 2)
        self.store.set_sample_review(project["id"], "case-4", "needs_review", "Check case")
        stale = self.store.decision_timeline(project["id"])
        self.assertFalse(stale["versions"][1]["evidence_current"])
        self.assertIsNone(stale["last_approved_reference"])

    def test_decision_timeline_latest_status_supersedes_old_approval(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Superseded", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.record_candidate_decision(project["id"], "approved", "Initial review")
        self.store.record_candidate_decision(project["id"], "needs_work", "Found an issue\nRecheck the sample")
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(tree)))
        timeline = self.store.decision_timeline(project["id"])
        self.assertEqual(timeline["versions"][1]["status"], "needs_work")
        self.assertEqual(timeline["versions"][1]["decision_count"], 2)
        self.assertIsNone(timeline["last_approved_reference"])

    def test_review_queue_tracks_returned_errors_and_saved_baseline(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Review", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        report = self.store.compare(project["id"])["review_queue"]
        self.assertEqual(report["counts"], {"persistent_wrong": 0, "regressed": 0, "relapsed": 4, "improved": 0})
        self.assertEqual(report["examples"][0]["earlier_correct_versions"], [2])
        self.store.set_baseline(project["id"], 2)
        revised = ProjectStore(self.root).compare(project["id"])["review_queue"]
        self.assertEqual(revised["baseline_version"], 2)
        self.assertEqual(revised["counts"]["regressed"], 4)
        self.assertEqual(revised["counts"]["relapsed"], 0)
        self.assertEqual(revised["classes"][0]["label"], "1")
        csv_text = self.store.export_review_csv(project["id"]).decode("utf-8-sig")
        self.assertEqual(len(csv_text.splitlines()), 5)
        self.assertIn("regressed,case-4,1,2,1,3,0,2", csv_text)

    def test_review_browser_filters_pages_and_exports_all_matching_cases(self):
        frame = pd.DataFrame({"sample_id": [f"case-{i}" for i in range(240)],
                              "x": [0] * 120 + [1] * 120, "target": [0] * 120 + [1] * 120})
        features = frame[["x"]]
        tree = DecisionTreeClassifier(random_state=1).fit(features, frame["target"])
        dummy = DummyClassifier(strategy="most_frequent").fit(features, frame["target"])
        project = self.store.create_project(name="Review pages", task="classification",
            dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=self.manifest,
            model=("tree.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("dummy.joblib", model_bytes(dummy)))
        first = self.store.review_cases(project["id"], category="regressed", class_label="1")
        self.assertEqual((first["total"], len(first["cases"]), first["has_more"]), (120, 50, True))
        self.assertEqual(first["cases"][0]["sample_id"], "case-120")
        last = self.store.review_cases(project["id"], category="regressed", class_label="1", offset=100)
        self.assertEqual((len(last["cases"]), last["has_more"]), (20, False))
        self.assertEqual(len(self.store.export_review_csv(project["id"], category="regressed", class_label="1").decode("utf-8-sig").splitlines()), 121)
        self.assertEqual(self.store.review_cases(project["id"], category="improved")["total"], 0)
        with self.assertRaisesRegex(ValueError, "Unknown review category"):
            self.store.review_cases(project["id"], category="missing")
        with self.assertRaisesRegex(ValueError, "Unknown actual class"):
            self.store.review_cases(project["id"], class_label="missing")

    def test_sample_history_tracks_classification_and_baseline(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Trace", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        self.store.set_baseline(project["id"], 2)
        trace = ProjectStore(self.root).sample_history(project["id"], "case-4")
        self.assertEqual(trace["baseline_version"], 2)
        self.assertEqual([point["correct"] for point in trace["history"]], [False, True, False])
        self.assertEqual([point.get("change") for point in trace["history"]], [None, "improved", "regressed"])
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.sample_history(project["id"], "missing")

    def test_sample_reviews_persist_filter_export_and_restore(self):
        model = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Review notes", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(model)))
        self.store.set_sample_review(project["id"], "case-4", "needs_review", "=check the label")
        self.store.set_sample_review(project["id"], "case-5", "resolved", "Confirmed")
        reopened = ProjectStore(self.root)
        self.assertEqual(reopened.sample_history(project["id"], "case-4")["review"]["status"], "needs_review")
        result = reopened.sample_reviews(project["id"], status="needs_review", search="label", limit=1)
        self.assertEqual((result["total"], result["counts"]["unreviewed"]), (1, 6))
        self.assertEqual(result["reviews"][0]["sample_id"], "case-4")
        export = reopened.export_sample_reviews_csv(project["id"]).decode("utf-8-sig")
        self.assertEqual(len(export.splitlines()), 3)
        self.assertIn("'=check the label", export)
        restored_store = ProjectStore(self.root / "restored-reviews")
        restored = restored_store.import_project(self.store.export_project(project["id"]))
        self.assertEqual(restored_store.sample_history(restored["id"], "case-5")["review"]["note"], "Confirmed")
        self.store.set_sample_review(project["id"], "case-4", "unreviewed", "")
        self.assertIsNone(self.store.sample_history(project["id"], "case-4")["review"])
        with self.assertRaisesRegex(ValueError, "valid review status"):
            self.store.set_sample_review(project["id"], "case-4", "done", "")
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.set_sample_review(project["id"], "missing", "needs_review", "")

    def test_review_freshness_tracks_prediction_changes_and_survives_restore(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Review freshness", task="classification",
            dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        project_id = project["id"]
        self.store.set_sample_review(project_id, "case-4", "resolved", "Checked at V1")
        self.store.set_sample_review(project_id, "case-0", "accepted_risk", "Also checked")
        self.assertEqual(self.store.sample_reviews(project_id)["changed_count"], 0)
        self.store.add_version(project_id, ("v2.joblib", model_bytes(tree)))
        changed = self.store.sample_reviews(project_id, changed=True)
        self.assertEqual((changed["total"], changed["changed_count"]), (1, 1))
        self.assertEqual(changed["reviews"][0]["sample_id"], "case-4")
        self.assertEqual((changed["reviews"][0]["reviewed_version"], changed["reviews"][0]["latest_version"]), (1, 2))
        self.assertEqual(changed["reviews"][0]["freshness"], "changed")
        self.assertEqual(self.store.sample_history(project_id, "case-4")["review"]["status"], "resolved")
        self.assertTrue(self.store.sample_history(project_id, "case-4")["review"]["changed_since_review"])
        self.assertEqual(self.store.sample_history(project_id, "case-0")["review"]["freshness"], "unchanged")
        csv_text = self.store.export_sample_reviews_csv(project_id, changed=True).decode("utf-8-sig")
        self.assertEqual(len(csv_text.splitlines()), 2)
        self.assertIn("reviewed_version,reviewed_prediction,latest_version,latest_prediction,freshness", csv_text)
        restored_store = ProjectStore(self.root / "restored-freshness")
        restored = restored_store.import_project(self.store.export_project(project_id))
        self.assertEqual(restored_store.sample_reviews(restored["id"], changed=True)["total"], 1)
        self.store.set_sample_review(project_id, "case-4", "investigating", "Rechecked at V2")
        self.assertEqual(self.store.sample_reviews(project_id, changed=True)["total"], 0)
        self.assertEqual(self.store.sample_history(project_id, "case-4")["review"]["reviewed_version"], 2)

    def test_legacy_review_has_unknown_freshness_until_saved_again(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Legacy review", task="classification",
            dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.set_sample_review(project["id"], "case-4", "resolved", "Old note")
        path = self.root / project["id"] / "review_notes.json"
        notes = json.loads(path.read_text())
        del notes["case-4"]["reviewed_version"]
        del notes["case-4"]["reviewed_prediction"]
        path.write_text(json.dumps(notes))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        result = self.store.sample_reviews(project["id"])
        self.assertEqual((result["changed_count"], result["reviews"][0]["freshness"]), (0, "unknown"))
        self.assertEqual(self.store.sample_reviews(project["id"], changed=True)["total"], 0)
        self.store.set_sample_review(project["id"], "case-4", "resolved", "Rechecked")
        self.assertEqual(self.store.sample_history(project["id"], "case-4")["review"]["freshness"], "unchanged")

    def test_regression_review_freshness_compares_numeric_predictions(self):
        frame = pd.DataFrame({"sample_id": ["a", "b"], "x": [1, 2], "target": [0.0, 1.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["x"], "trusted_model_files": True}).encode()
        def constant(value):
            return DummyRegressor(strategy="constant", constant=value).fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Numeric review", task="regression",
            dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("v1.joblib", model_bytes(constant(0.0))))
        self.store.set_sample_review(project["id"], "a", "resolved", "Checked at V1")
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(constant(1.0))))
        changed = self.store.sample_reviews(project["id"], changed=True)
        self.assertEqual(changed["total"], 1)
        self.assertEqual(changed["reviews"][0]["reviewed_prediction"], 0.0)
        self.assertEqual(changed["reviews"][0]["latest_prediction"], 1.0)
        self.assertEqual(changed["reviews"][0]["freshness"], "changed")

    def test_sample_review_export_includes_rows_beyond_first_page(self):
        frame = pd.DataFrame({"sample_id": [f"case-{i}" for i in range(120)],
                              "x": [0] * 60 + [1] * 60, "target": [0] * 60 + [1] * 60})
        model = DummyClassifier(strategy="most_frequent").fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Many reviews", task="classification",
            dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=self.manifest,
            model=("v1.joblib", model_bytes(model)))
        for index in range(105):
            self.store.set_sample_review(project["id"], f"case-{index}", "needs_review", "Check")
        first = self.store.sample_reviews(project["id"], status="needs_review")
        self.assertEqual((first["total"], len(first["reviews"]), first["has_more"]), (105, 50, True))
        self.assertEqual(len(self.store.export_sample_reviews_csv(project["id"], status="needs_review").decode("utf-8-sig").splitlines()), 106)

    def test_class_cohorts_find_lost_success_and_best_class_version(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Class cohorts", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        result = ProjectStore(self.root).cohort_insights(project["id"], class_label="1", status="lost_prior_success", limit=2)
        self.assertEqual(result["counts"], {"never_correct": 0, "lost_prior_success": 4, "latest_correct": 4})
        self.assertEqual((result["total"], len(result["cases"]), result["has_more"]), (4, 2, True))
        self.assertEqual(result["cases"][0]["correct_versions"], [2])
        self.assertEqual(result["cases"][0]["version_outcomes"], [False, True, False])
        self.assertEqual(result["cases"][0]["direction_changes"], 2)
        self.assertEqual(result["stability"]["selected_unstable"], 4)
        self.assertEqual(self.store.cohort_insights(project["id"], class_label="1", pattern="unstable")["total"], 4)
        self.assertEqual(self.store.cohort_insights(project["id"], class_label="1", pattern="stable")["total"], 0)
        self.assertEqual(result["trajectory_sample_count"], 4)
        self.assertEqual([(point["never_correct"], point["lost_prior_success"], point["correct"])
                          for point in result["trajectory"]], [(4, 0, 0), (0, 0, 4), (0, 4, 0)])
        all_classes = self.store.cohort_insights(project["id"])
        self.assertEqual(all_classes["trajectory_sample_count"], 8)
        self.assertEqual((all_classes["trajectory"][-1]["lost_prior_success"], all_classes["trajectory"][-1]["correct"]), (4, 4))
        class_one = next(item for item in result["classes"] if item["label"] == "1")
        self.assertEqual((class_one["best_version"], class_one["best_accuracy"], class_one["latest_accuracy"]), (2, 1.0, 0.0))
        self.assertEqual(self.store.cohort_insights(project["id"], class_label="1", status="lost_prior_success", offset=2)["cases"][0]["sample_id"], "case-6")
        exported = self.store.export_cohort_csv(project["id"], class_label="1", status="lost_prior_success").decode("utf-8-sig")
        self.assertEqual(len(exported.splitlines()), 5)
        self.assertIn("case-4,1,3,0,lost_prior_success,2", exported)
        filtered_export = self.store.export_cohort_csv(project["id"], class_label="1", pattern="unstable").decode("utf-8-sig")
        self.assertEqual(len(filtered_export.splitlines()), 5)
        self.assertIn("correctness_switches,version_outcomes", filtered_export)
        self.assertIn("wrong;correct;wrong", filtered_export)
        with self.assertRaisesRegex(ValueError, "stability pattern"):
            self.store.cohort_insights(project["id"], pattern="unknown")
        with self.assertRaisesRegex(ValueError, "Unknown cohort"):
            self.store.cohort_insights(project["id"], status="missing")
        with self.assertRaisesRegex(ValueError, "Unknown actual class"):
            self.store.cohort_insights(project["id"], class_label="missing")

    def test_class_cohorts_detect_samples_never_correct(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Never correct", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(dummy)))
        result = self.store.cohort_insights(project["id"], status="never_correct")
        self.assertEqual(result["total"], 4)
        self.assertEqual([item["sample_id"] for item in result["cases"]], ["case-4", "case-5", "case-6", "case-7"])

    def test_history_frontier_classification_compares_all_earlier_versions(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Frontier", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        solved = self.store.history_frontier(project["id"], category="newly_solved", class_label="1", limit=2)
        self.assertEqual(solved["counts"]["newly_solved"], 4)
        self.assertEqual((solved["total"], len(solved["cases"]), solved["has_more"]), (4, 2, True))
        self.assertEqual(solved["cases"][0]["sample_id"], "case-4")
        self.assertEqual(solved["cases"][0]["prior_correct"], 0)
        self.assertEqual(self.store.history_frontier(project["id"], category="newly_solved", offset=2, limit=2)["cases"][0]["sample_id"], "case-6")
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        latest = ProjectStore(self.root).history_frontier(project["id"])
        self.assertEqual(latest["counts"]["latest_wrong_mixed"], 4)
        self.assertEqual(latest["counts"]["always_correct"], 4)
        self.assertEqual(latest["counts"]["newly_broken"], 0)
        self.assertEqual(latest["classes"][1]["latest_wrong_mixed"], 4)
        self.assertEqual(self.store.history_frontier(project["id"], category="latest_wrong_mixed", class_label="1")["total"], 4)
        self.assertEqual(len(self.store.export_history_frontier_csv(project["id"], category="latest_wrong_mixed").decode("utf-8-sig").splitlines()), 5)
        with self.assertRaisesRegex(ValueError, "Unknown historical frontier category"):
            self.store.history_frontier(project["id"], category="missing")
        with self.assertRaisesRegex(ValueError, "Unknown actual class"):
            self.store.history_frontier(project["id"], class_label="missing")

    def test_history_frontier_detects_new_classification_regression(self):
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Broken", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        result = self.store.history_frontier(project["id"], category="newly_broken")
        self.assertEqual(result["total"], 4)
        self.assertEqual(result["cases"][0]["prior_correct"], 2)

    def test_history_frontier_export_neutralizes_formula_ids_and_checks_alignment(self):
        frame = self.frame.copy()
        frame.loc[4, "sample_id"] = "=1+1"
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="CSV safety", task="classification",
            dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=self.manifest,
            model=("v1.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(dummy)))
        exported = self.store.export_history_frontier_csv(project["id"], category="newly_broken").decode("utf-8-sig")
        self.assertIn("'=1+1", exported)
        saved = self.root / project["id"] / "v2_predictions.json"
        data = json.loads(saved.read_text())
        data["rows"][0]["sample_id"] = "wrong-id"
        saved.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "not aligned"):
            self.store.history_frontier(project["id"])

    def test_history_frontier_regression_uses_each_samples_prior_error_range(self):
        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [1, 2, 3], "target": [0.0, 5.0, 10.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["x"], "trusted_model_files": True}).encode()
        def constant(value):
            return DummyRegressor(strategy="constant", constant=value).fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Reg frontier", task="regression",
            dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("v1.joblib", model_bytes(constant(5))))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(constant(10))))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(constant(0))))
        result = self.store.history_frontier(project["id"])
        self.assertEqual(result["counts"], {"new_best": 1, "new_worst": 1, "within_history": 1})
        self.assertEqual(self.store.history_frontier(project["id"], category="new_best")["cases"][0]["sample_id"], "a")
        self.assertEqual(self.store.history_frontier(project["id"], category="new_worst")["cases"][0]["sample_id"], "c")
        self.assertEqual(self.store.history_frontier(project["id"], category="within_history")["cases"][0]["sample_id"], "b")
        self.assertEqual(len(self.store.export_history_frontier_csv(project["id"]).decode("utf-8-sig").splitlines()), 4)
        with self.assertRaisesRegex(ValueError, "Unknown actual class"):
            self.store.history_frontier(project["id"], class_label="1")

    def test_version_matrix_compares_every_pair_and_windows_large_timelines(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Matrix", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v4.joblib", model_bytes(tree)))
        result = ProjectStore(self.root).version_matrix(project["id"])
        self.assertEqual((result["sample_count"], result["total_versions"], len(result["pairs"])), (8, 4, 6))
        pairs = {(pair["earlier"], pair["later"]): pair for pair in result["pairs"]}
        self.assertEqual((pairs[(1, 2)]["agreement_count"], pairs[(1, 2)]["improved"], pairs[(1, 2)]["regressed"]), (4, 4, 0))
        self.assertEqual((pairs[(2, 3)]["agreement_rate"], pairs[(2, 3)]["improved"], pairs[(2, 3)]["regressed"]), (0.5, 0, 4))
        self.assertEqual((pairs[(1, 3)]["agreement_rate"], pairs[(1, 3)]["accuracy_change"]), (1.0, 0.0))
        self.assertEqual(result["versions"][1]["class_metrics"][1]["accuracy"], 1.0)
        window = self.store.version_matrix(project["id"], start=2, limit=2)
        self.assertEqual([(item["earlier"], item["later"]) for item in window["pairs"]], [(2, 3)])
        self.assertEqual([item["number"] for item in window["versions"]], [2, 3])
        self.assertEqual(len(self.store.export_version_matrix_csv(project["id"]).decode("utf-8-sig").splitlines()), 7)
        self.assertEqual(len(self.store.export_version_class_matrix_csv(project["id"]).decode("utf-8-sig").splitlines()), 9)
        with self.assertRaisesRegex(ValueError, "between 2 and 20"):
            self.store.version_matrix(project["id"], limit=21)
        with self.assertRaisesRegex(ValueError, "leave at least two"):
            self.store.version_matrix(project["id"], start=4)

    def test_version_matrix_regression_describes_prediction_and_error_changes(self):
        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [1, 2, 3], "target": [0.0, 5.0, 10.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["x"], "trusted_model_files": True}).encode()
        def constant(value):
            return DummyRegressor(strategy="constant", constant=value).fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Reg matrix", task="regression",
            dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("v1.joblib", model_bytes(constant(5))))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(constant(10))))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(constant(0))))
        result = self.store.version_matrix(project["id"])
        pairs = {(pair["earlier"], pair["later"]): pair for pair in result["pairs"]}
        self.assertEqual((pairs[(1, 2)]["mean_prediction_gap"], pairs[(1, 2)]["max_prediction_gap"]), (5.0, 5.0))
        self.assertEqual((pairs[(1, 2)]["improved"], pairs[(1, 2)]["regressed"], pairs[(1, 2)]["unchanged"]), (1, 2, 0))
        self.assertAlmostEqual(pairs[(1, 2)]["mae_change"], 5 / 3)
        self.assertEqual((pairs[(2, 3)]["mean_prediction_gap"], pairs[(2, 3)]["improved"]), (10.0, 1))
        self.assertEqual(len(self.store.export_version_matrix_csv(project["id"]).decode("utf-8-sig").splitlines()), 4)
        with self.assertRaisesRegex(ValueError, "only available for classification"):
            self.store.export_version_class_matrix_csv(project["id"])

    def test_version_matrix_rejects_misaligned_saved_predictions(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Alignment", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(dummy)))
        saved = self.root / project["id"] / "v2_predictions.json"
        data = json.loads(saved.read_text())
        data["rows"].pop()
        saved.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "not aligned"):
            self.store.version_matrix(project["id"])

    def test_prediction_consensus_classification_votes_filters_and_csv(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Consensus", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(tree)))
        result = self.store.prediction_consensus(project["id"])
        self.assertEqual(result["counts"]["unanimous_correct"], 4)
        self.assertEqual(result["counts"]["plurality_wrong"], 4)
        self.assertEqual(result["cases"][0]["consensus_prediction"], "0")
        self.assertTrue(result["cases"][0]["latest_differs"])
        self.assertEqual(result["cases"][0]["support_rate"], 2 / 3)
        filtered = self.store.prediction_consensus(project["id"], status="plurality_wrong",
            class_label="1", latest_differs=True, limit=2)
        self.assertEqual((filtered["total"], len(filtered["cases"]), filtered["has_more"]), (4, 2, True))
        export = self.store.export_prediction_consensus_csv(project["id"], status="plurality_wrong",
            class_label="1", latest_differs=True).decode("utf-8-sig")
        self.assertEqual(len(export.splitlines()), 5)
        self.assertIn("v3_prediction", export.splitlines()[0])
        self.store.add_version(project["id"], ("v4.joblib", model_bytes(tree)))
        tied = self.store.prediction_consensus(project["id"], status="tied_vote")
        self.assertEqual(tied["total"], 4)
        self.assertIsNone(tied["cases"][0]["consensus_prediction"])
        with self.assertRaisesRegex(ValueError, "Unknown prediction consensus status"):
            self.store.prediction_consensus(project["id"], status="not-a-status")

    def test_prediction_consensus_regression_spread_and_alignment(self):
        frame = pd.DataFrame({"sample_id": ["=a", "b", "c"], "x": [1, 2, 3], "target": [0.0, 5.0, 10.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["x"], "trusted_model_files": True}).encode()
        def constant(value):
            return DummyRegressor(strategy="constant", constant=value).fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Regression consensus", task="regression",
            dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("v1.joblib", model_bytes(constant(5))))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(constant(10))))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(constant(0))))
        result = self.store.prediction_consensus(project["id"], status="latest_new_low")
        self.assertEqual(result["total"], 3)
        self.assertEqual((result["cases"][0]["prediction_range"], result["cases"][0]["prior_median"]), (10.0, 7.5))
        export = self.store.export_prediction_consensus_csv(project["id"]).decode("utf-8-sig")
        self.assertEqual(len(export.splitlines()), 4)
        self.assertIn("'=a", export)
        with self.assertRaisesRegex(ValueError, "requires classification"):
            self.store.prediction_consensus(project["id"], latest_differs=True)
        saved = self.root / project["id"] / "v2_predictions.json"
        data = json.loads(saved.read_text())
        data["rows"][0]["sample_id"] = "changed"
        saved.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "not aligned"):
            self.store.prediction_consensus(project["id"])

    def test_review_rows_are_disjoint_and_aligned(self):
        records = [
            [{"sample_id": "=1+1", "actual": "A", "prediction": "A"}, {"sample_id": "b", "actual": "B", "prediction": "A"}],
            [{"sample_id": "=1+1", "actual": "A", "prediction": "B"}, {"sample_id": "b", "actual": "B", "prediction": "A"}],
        ]
        summary, rows = _review_rows(records, 1, 2)
        self.assertEqual(summary["counts"], {"persistent_wrong": 1, "regressed": 1, "relapsed": 0, "improved": 0})
        self.assertEqual([row["category"] for row in rows], ["regressed", "persistent_wrong"])
        with self.assertRaisesRegex(ValueError, "aligned"):
            _review_rows([records[0], [{**records[1][0], "sample_id": "other"}, records[1][1]]], 1, 2)

    def test_review_csv_neutralizes_spreadsheet_formulas(self):
        frame = self.frame.copy()
        frame.loc[4, "sample_id"] = "=1+1"
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="CSV", task="classification", dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        exported = self.store.export_review_csv(project["id"]).decode("utf-8-sig")
        self.assertIn("improved,'=1+1,1,1,0,2,1,", exported)
        self.assertNotIn("improved,=1+1", exported)
        cohort_export = self.store.export_cohort_csv(project["id"]).decode("utf-8-sig")
        self.assertIn("'=1+1", cohort_export)
        self.assertNotIn("\n=1+1", cohort_export)

    def test_review_csv_route_returns_downloadable_content(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Download", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        handler = handler_type.__new__(handler_type)
        handler.path = f"/api/projects/{project['id']}/review.csv"
        handler.wfile = BytesIO()
        handler.send_response = MagicMock()
        handler.send_header = MagicMock()
        handler.end_headers = MagicMock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn(b"improved,case-4", handler.wfile.getvalue())
        self.assertIn("text/csv; charset=utf-8", [call.args[1] for call in handler.send_header.call_args_list])
        handler.path = f"/api/projects/{project['id']}/cohorts.csv?status=latest_correct"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.send_header.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn(b"latest_correct", handler.wfile.getvalue())
        self.assertIn("text/csv; charset=utf-8", [call.args[1] for call in handler.send_header.call_args_list])
        handler.path = f"/api/projects/{project['id']}/cohorts?pattern=stable"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn(b'"stability"', handler.wfile.getvalue())
        handler.path = f"/api/projects/{project['id']}/frontier?category=newly_solved&class=1&limit=2"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        frontier = json.loads(handler.wfile.getvalue())
        self.assertEqual((frontier["total"], len(frontier["cases"])), (4, 2))
        latest_correct = self.store.history_frontier(project["id"], category="latest_correct")
        latest_wrong = self.store.history_frontier(project["id"], category="latest_wrong")
        self.assertEqual(latest_correct["total"] + latest_wrong["total"], frontier["sample_count"])
        self.assertTrue(all(item["latest_correct"] for item in latest_correct["cases"]))
        self.assertTrue(all(not item["latest_correct"] for item in latest_wrong["cases"]))
        handler.path = f"/api/projects/{project['id']}/frontier.csv?category=newly_solved&class=1"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.send_header.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(len(handler.wfile.getvalue().decode("utf-8-sig").splitlines()), 5)
        self.store.set_sample_review(project["id"], "case-4", "needs_review", "Check prediction")
        handler.path = f"/api/projects/{project['id']}/sample-reviews?status=needs_review"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(handler.wfile.getvalue())["reviews"][0]["sample_id"], "case-4")
        handler.path = f"/api/projects/{project['id']}/sample-reviews?changed=1"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(handler.wfile.getvalue())["total"], 0)
        handler.path = f"/api/projects/{project['id']}/sample-reviews.csv?status=needs_review"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.send_header.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn("case-4,needs_review,Check prediction", handler.wfile.getvalue().decode("utf-8-sig"))

        handler.path = f"/api/projects/{project['id']}/consensus?status=plurality_correct&limit=2"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn(b'"counts"', handler.wfile.getvalue())
        handler.path = f"/api/projects/{project['id']}/consensus.csv"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.send_header.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertIn("v2_prediction", handler.wfile.getvalue().decode("utf-8-sig"))
        self.assertIn("text/csv; charset=utf-8", [call.args[1] for call in handler.send_header.call_args_list])
        handler.path = f"/api/projects/{project['id']}/matrix?start=1"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(len(json.loads(handler.wfile.getvalue())["pairs"]), 1)
        handler.path = f"/api/projects/{project['id']}/matrix.csv?start=1"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.send_header.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(len(handler.wfile.getvalue().decode("utf-8-sig").splitlines()), 2)
        handler.path = f"/api/projects/{project['id']}/class-matrix.csv?start=1"
        handler.wfile = BytesIO()
        handler.send_response.reset_mock()
        handler.do_GET()
        handler.send_response.assert_called_once_with(200)
        self.assertEqual(len(handler.wfile.getvalue().decode("utf-8-sig").splitlines()), 5)

    def test_review_and_sample_history_routes(self):
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Routes", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(tree)))
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)

        def get(path):
            handler = handler_type.__new__(handler_type)
            handler.path = path
            handler.wfile = BytesIO()
            handler.send_response = MagicMock()
            handler.send_header = MagicMock()
            handler.end_headers = MagicMock()
            handler.do_GET()
            handler.send_response.assert_called_once_with(200)
            return json.loads(handler.wfile.getvalue())

        review = get(f"/api/projects/{project['id']}/review?category=improved&class=1&limit=2&offset=2")
        self.assertEqual([item["sample_id"] for item in review["cases"]], ["case-6", "case-7"])
        self.assertEqual(review["total"], 4)
        trace = get(f"/api/projects/{project['id']}/sample?sample_id=case-4")
        self.assertEqual([point["correct"] for point in trace["history"]], [False, True])
        cohorts = get(f"/api/projects/{project['id']}/cohorts?class=1&status=latest_correct&limit=2")
        self.assertEqual((cohorts["total"], len(cohorts["cases"])), (4, 2))

    def test_backup_restores_complete_timeline_without_replacing_original(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset, manifest=self.manifest, model=("baseline.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(candidate)))
        self.store.set_version_note(project["id"], 2, "Better on class 1")
        archive = self.store.export_project(project["id"])
        other_root = self.root / "other-installation"
        restored_store = ProjectStore(other_root)
        restored = restored_store.import_project(archive)
        self.assertNotEqual(restored["id"], project["id"])
        self.assertEqual(restored["versions"][1]["note"], "Better on class 1")
        self.assertEqual(restored_store.compare(restored["id"])["comparisons"][0]["improved"], 4)
        self.assertEqual(len(self.store.list_projects()), 1)
        self.assertEqual(len(restored_store.list_projects()), 1)

    def test_explanation_rankings_are_saved_and_restored(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Explanations", task="classification", dataset=self.dataset, manifest=self.manifest, model=("baseline.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(candidate)))
        result = self.store.explanation_timeline(project["id"])
        self.assertTrue(result["available"])
        versions = result["project"]["versions"]
        self.assertTrue(versions[1]["explanations"]["lime"]["available"])
        self.assertEqual(versions[1]["explanations"]["lime"]["features"][0]["feature"], "x")
        self.assertIn("explanations", ProjectStore(self.root).get_project(project["id"])["versions"][1])
        restored = ProjectStore(self.root / "restored").import_project(self.store.export_project(project["id"]))
        self.assertEqual(restored["versions"][1]["explanations"], versions[1]["explanations"])
        self.assertEqual(result["baseline_version"], 1)
        self.assertEqual(result["comparisons"]["lime"][1]["accuracy_change"], 0.5)
        self.assertIsNone(result["comparisons"]["lime"][1]["rank_correlation"])
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(baseline)))
        self.store.set_baseline(project["id"], 2)
        updated = self.store.explanation_timeline(project["id"])
        self.assertEqual(updated["baseline_version"], 2)
        self.assertEqual(updated["comparisons"]["lime"][0]["accuracy_change"], -0.5)

    def test_upload_can_select_one_tabular_explanation_method_per_version(self):
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        item = ("tree.joblib", model_bytes(tree))
        project = self.store.create_project(
            name="Selected methods", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=item, explanation_method="tree_shap",
        )
        self.store.add_versions(project["id"], [item], explanation_method="lime")
        result = self.store.explanation_timeline(project["id"])
        first, second = result["project"]["versions"]
        self.assertEqual(first["explanation_method"], "tree_shap")
        self.assertEqual(second["explanation_method"], "lime")
        self.assertEqual(set(first["explanations"]), {"tree_shap"})
        self.assertEqual(set(second["explanations"]), {"lime"})
        self.assertFalse(result["comparisons"]["tree_shap"][1]["available"])
        self.assertFalse(result["comparisons"]["lime"][1]["available"])
        self.assertEqual(self.store.audit_project(project["id"])["failed_count"], 0)
        restored_store = ProjectStore(self.root / "selected-method-restore")
        restored = restored_store.import_project(self.store.export_project(project["id"]))
        self.assertEqual(restored_store.audit_project(restored["id"])["failed_count"], 0)
        with self.assertRaisesRegex(ValueError, "Tree SHAP"):
            self.store.add_versions(project["id"], [item], explanation_method="unknown")

    def test_explanation_review_compares_arbitrary_versions_from_verified_cache(self):
        frame = pd.DataFrame({"sample_id": [f"row-{i}" for i in range(8)],
                              "a": [0, 1] * 4, "b": [1, 0] * 4,
                              "c": [0, 0, 1, 1] * 2, "target": [0, 1] * 4})
        features = frame[["a", "b", "c"]]
        model = DecisionTreeClassifier(random_state=1).fit(features, frame["target"])
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id",
                               "feature_columns": ["a", "b", "c"], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Rank review", task="classification",
            dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=manifest,
            model=("first.joblib", model_bytes(model)))
        for name in ("middle.joblib", "latest.joblib"):
            self.store.add_version(project["id"], (name, model_bytes(model)))

        def summary(method, values):
            return {"available": True, "method": method, "note": "Saved ranking.",
                    "features": [{"feature": key, "importance": value} for key, value in values]}
        rankings = [
            summary("tree_shap", [("a", 3), ("b", 2), ("c", 1)]),
            summary("tree_shap", [("b", 3), ("a", 2), ("c", 1)]),
            summary("tree_shap", [("c", 3), ("b", 2), ("a", 1)]),
        ]
        limes = [summary("lime", [("a", 3), ("b", 2), ("c", 1)]) for _ in range(3)]
        with patch("xai_regression.projects._tabular_shap_summary", side_effect=rankings), \
             patch("xai_regression.projects._tabular_lime_summary", side_effect=limes):
            self.store.explanation_timeline(project["id"])
        with patch("xai_regression.projects.load_uploaded_model", side_effect=AssertionError("Cached review must not load models")):
            review = self.store.explanation_review(project["id"], 2, 3, "tree_shap")
        self.assertEqual((review["reference_version"], review["target_version"]), (2, 3))
        self.assertEqual(review["comparison"]["rank_correlation"], -0.5)
        self.assertEqual(review["feature_movements"][0]["feature"], "c")
        self.assertEqual(review["feature_movements"][0]["rank_gain"], 2)
        self.assertEqual(len(review["trend"]), 3)
        self.assertEqual(review["trend"][1]["rank_correlation"], 1.0)
        self.assertEqual(self.store.explanation_review(project["id"], 1, 3, "lime")["comparison"]["rank_correlation"], 1.0)
        with self.assertRaisesRegex(ValueError, "two different"):
            self.store.explanation_review(project["id"], 2, 2, "lime")
        with self.assertRaisesRegex(ValueError, "available explanation method"):
            self.store.explanation_review(project["id"], 1, 3, "permutation")

        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project['id']}/explanation-review?reference=2&target=3&method=tree_shap"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["target_version"], 3)
        invalid = handler_type.__new__(handler_type)
        invalid.path = f"/api/projects/{project['id']}/explanation-review?reference=2&target=2&method=tree_shap"
        invalid.wfile = BytesIO()
        invalid.send_response = MagicMock()
        invalid.send_header = MagicMock()
        invalid.end_headers = MagicMock()
        invalid.do_GET()
        invalid.send_response.assert_called_once_with(400)

    def test_explanation_cache_audit_rejects_tampering_and_refresh_repairs_it(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Cache audit", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("tree.joblib", model_bytes(model)))
        project_id = project["id"]
        self.store.explanation_timeline(project_id)
        with patch("xai_regression.projects.load_uploaded_model", side_effect=AssertionError("audit must not execute models")):
            report = self.store.audit_project(project_id)
        self.assertEqual(report["status"], "verified")
        self.assertEqual([item["status"] for item in report["checks"] if "tabular explanations" in item["item"]], ["verified"])
        path = self.store._directory(project_id) / "project.json"
        metadata = json.loads(path.read_text())
        metadata["versions"][0]["explanations"]["lime"]["features"][0]["importance"] += 1
        path.write_text(json.dumps(metadata))
        self.assertEqual(self.store.audit_project(project_id)["status"], "failed")
        with self.assertRaisesRegex(ValueError, "Recompute saved explanations"):
            self.store.explanation_timeline(project_id)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ProjectStore(self.root / "rejected").import_project(self.store.export_project(project_id))
        repaired = self.store.explanation_timeline(project_id, refresh=True)
        self.assertTrue(repaired["available"])
        self.assertEqual(self.store.audit_project(project_id)["status"], "verified")

    def test_legacy_explanation_cache_is_limited_but_readable(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Older cache", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("tree.joblib", model_bytes(model)))
        self.store.explanation_timeline(project["id"])
        path = self.store._directory(project["id"]) / "project.json"
        metadata = json.loads(path.read_text())
        metadata["versions"][0].pop("explanation_sha256")
        path.write_text(json.dumps(metadata))
        self.assertEqual(self.store.audit_project(project["id"])["status"], "limited")
        with patch("xai_regression.projects.load_uploaded_model", side_effect=AssertionError("legacy cache should be reused")):
            self.assertTrue(self.store.explanation_timeline(project["id"])["available"])

    def test_explanation_refresh_route_requires_trust_confirmation(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Refresh route", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("tree.joblib", model_bytes(model)))
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)

        def post(confirmed):
            payload = (b"--boundary\r\nContent-Disposition: form-data; name=\"confirm\"\r\n\r\n" +
                       (b"on" if confirmed else b"off") + b"\r\n--boundary--\r\n")
            route = handler_type.__new__(handler_type)
            route.path = f"/api/projects/{project['id']}/explanations-refresh"
            route.headers = {"Content-Length": str(len(payload)), "Content-Type": "multipart/form-data; boundary=boundary"}
            route.rfile = BytesIO(payload)
            route.wfile = BytesIO()
            route.send_response = MagicMock()
            route.send_header = MagicMock()
            route.end_headers = MagicMock()
            route.do_POST()
            return route

        rejected = post(False)
        rejected.send_response.assert_called_once_with(400)
        accepted = post(True)
        accepted.send_response.assert_called_once_with(200)
        self.assertTrue(json.loads(accepted.wfile.getvalue())["available"])

    def test_explanation_similarity_handles_reversed_and_tied_rankings(self):
        def summary(values):
            return {"available": True, "features": [
                {"feature": f"f{index}", "importance": value}
                for index, value in enumerate(values)
            ]}
        reversed_ranks = _compare_explanation_rankings(summary([6, 5, 4, 3, 2, 1]), summary([1, 2, 3, 4, 5, 6]))
        self.assertAlmostEqual(reversed_ranks["rank_correlation"], -1.0)
        self.assertEqual((reversed_ranks["top_feature_overlap"], reversed_ranks["top_feature_total"]), (4, 5))
        tied = _compare_explanation_rankings(summary([1, 1, 0]), summary([1, 1, 0]))
        self.assertAlmostEqual(tied["rank_correlation"], 1.0)
        self.assertEqual(tied["top_feature_overlap"], 2)
        self.assertIsNone(_compare_explanation_rankings(summary([0, 0, 0]), summary([1, 2, 3]))["rank_correlation"])
        self.assertFalse(_compare_explanation_rankings(summary([1, 2]), summary([1]))["available"])

    def test_regression_explanation_timeline_is_cached_and_restored(self):
        model = DummyRegressor().fit(self.features, self.labels)
        tree = DecisionTreeRegressor(random_state=1).fit(self.features, self.labels)
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Numeric", task="regression", dataset=self.dataset, manifest=manifest, model=("numeric.joblib", model_bytes(model)))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(tree)))
        result = self.store.explanation_timeline(project["id"])
        self.assertTrue(result["available"])
        self.assertEqual(result["methods"], ["permutation"])
        self.assertEqual(result["project"]["versions"][0]["explanations"]["permutation"]["features"][0]["importance"], 0)
        candidate = result["project"]["versions"][1]["explanations"]["permutation"]
        self.assertEqual((candidate["rows"], candidate["repeats"]), (8, 3))
        self.assertGreater(candidate["features"][0]["importance"], 0)
        self.assertEqual(candidate["features"][0]["feature"], "x")
        self.assertLess(result["comparisons"]["permutation"][1]["mae_change"], 0)
        from unittest.mock import patch
        with patch("joblib.load", side_effect=AssertionError("Cached explanations must not load models")):
            self.assertEqual(self.store.explanation_timeline(project["id"])["comparisons"], result["comparisons"])
            review = self.store.explanation_review(project["id"], 2, 1, "permutation")
        self.assertEqual(review["metric"], "mae")
        self.assertGreater(review["metric_change"], 0)
        self.assertEqual(review["reference_version"], 2)
        restored = ProjectStore(self.root / "restored-regression").import_project(self.store.export_project(project["id"]))
        self.assertEqual(restored["versions"][1]["explanations"], result["project"]["versions"][1]["explanations"])
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(model)))
        self.store.set_baseline(project["id"], 2)
        revised = self.store.explanation_timeline(project["id"])
        self.assertGreater(revised["comparisons"]["permutation"][0]["mae_change"], 0)

    def test_regression_permutations_are_deterministic_and_validate_predictions(self):
        frame = pd.DataFrame({"x": list(range(8)), "unused": [0] * 8})
        labels = pd.Series(list(range(8)))
        tree = DecisionTreeRegressor(random_state=1).fit(frame, labels)
        first = _regression_permutation_summary(tree, frame, labels, row_limit=6, feature_limit=1)
        second = _regression_permutation_summary(tree, frame, labels, row_limit=6, feature_limit=1)
        self.assertEqual(first, second)
        self.assertTrue(first["truncated"])
        self.assertEqual(first["rows"], 6)
        self.assertGreater(first["features"][0]["importance"], 0)

    def test_image_explanation_timeline_aligns_versions_and_uses_cache(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "image_shape": [1, 1], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Image shaped", task="classification", dataset=self.dataset, manifest=manifest, model=("image.joblib", model_bytes(model)))
        self.store.add_version(project["id"], ("image2.joblib", model_bytes(model)))
        explanation = ([[[1.0]]] * 8, {"method": "tree_shap", "label": "Tree SHAP", "note": "Fixture"})
        with patch("xai_regression.projects._model_explanations", return_value=explanation) as calculate:
            result = self.store.explanation_timeline(project["id"])
        self.assertEqual(calculate.call_count, 2)
        self.assertTrue(result["available"])
        self.assertEqual(result["kind"], "image")
        self.assertEqual(result["sample_ids"], [f"case-{i}" for i in range(8)])
        self.assertEqual(result["comparisons"][1]["comparable"], 8)
        self.assertEqual(result["comparisons"][1]["mean_similarity"], 1.0)
        with patch("xai_regression.projects.load_uploaded_model", side_effect=AssertionError("cache should avoid model loading")):
            cached = ProjectStore(self.root).explanation_timeline(project["id"])
        self.assertEqual(cached["comparisons"], result["comparisons"])
        restored = ProjectStore(self.root / "restored").import_project(self.store.export_project(project["id"]))
        with patch("xai_regression.projects.load_uploaded_model", side_effect=AssertionError("backup should retain cache")):
            self.assertEqual(ProjectStore(self.root / "restored").explanation_timeline(restored["id"])["comparisons"], result["comparisons"])

    def test_48_sample_image_explanation_backup_can_be_audited_and_restored(self):
        frame = pd.DataFrame({"sample_id": [f"image-{index}" for index in range(48)],
                              "x": [index % 2 for index in range(48)],
                              "target": [index % 2 for index in range(48)]})
        manifest = json.dumps({"task": "classification", "label_column": "target",
                               "id_column": "sample_id", "feature_columns": ["x"],
                               "image_shape": [1, 1], "trusted_model_files": True}).encode()
        model = DecisionTreeClassifier(random_state=1).fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="48 image maps", task="classification",
            dataset=("samples.csv", frame.to_csv(index=False).encode()),
            manifest=manifest, model=("model.joblib", model_bytes(model)))
        explanation = ([[[1.0]]] * 48,
                       {"method": "tree_shap", "label": "Tree SHAP", "note": "Fixture"})
        with patch("xai_regression.projects._model_explanations", return_value=explanation):
            result = self.store.explanation_timeline(project["id"])
        self.assertEqual(len(result["sample_ids"]), 48)
        self.assertEqual(self.store.audit_project(project["id"])["failed_count"], 0)
        restored_store = ProjectStore(self.root / "restored-48")
        restored = restored_store.import_project(self.store.export_project(project["id"]))
        self.assertEqual(restored_store.audit_project(restored["id"])["failed_count"], 0)

    def test_image_explanation_cache_rejects_bad_maps_and_refreshes(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "image_shape": [1, 1], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Image cache", task="classification", dataset=self.dataset,
            manifest=manifest, model=("image.joblib", model_bytes(model)))
        explanation = ([[[1.0]]] * 8, {"method": "tree_shap", "label": "Tree SHAP", "note": "Fixture"})
        with patch("xai_regression.projects._model_explanations", return_value=explanation):
            self.store.explanation_timeline(project["id"])
        path = self.store._directory(project["id"]) / "project.json"
        metadata = json.loads(path.read_text())
        metadata["versions"][0]["image_explanations"]["maps"][0] = [[float("nan")]]
        path.write_text(json.dumps(metadata))
        self.assertEqual(self.store.audit_project(project["id"])["status"], "failed")
        with self.assertRaisesRegex(ValueError, "Recompute saved explanations"):
            self.store.explanation_timeline(project["id"])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ProjectStore(self.root / "rejected-image").import_project(self.store.export_project(project["id"]))
        with patch("xai_regression.projects._model_explanations", return_value=explanation):
            self.store.explanation_timeline(project["id"], refresh=True)
        self.assertEqual(self.store.audit_project(project["id"])["status"], "verified")

    def test_image_explanation_timeline_does_not_compare_different_methods(self):
        model = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "image_shape": [1, 1], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Image methods", task="classification", dataset=self.dataset, manifest=manifest, model=("tree.joblib", model_bytes(model)))
        self.store.add_version(project["id"], ("other.joblib", model_bytes(model)))
        first = ([[[1.0]]] * 8, {"method": "tree_shap", "label": "Tree SHAP", "note": "Fixture"})
        second = ([[[1.0]]] * 8, {"method": "pixel_occlusion", "label": "Pixel occlusion", "note": "Fixture"})
        with patch("xai_regression.projects._model_explanations", side_effect=[first, second]):
            result = self.store.explanation_timeline(project["id"])
        self.assertEqual(result["comparisons"][1]["comparable"], 0)
        self.assertIsNone(result["comparisons"][1]["mean_similarity"])
        self.assertIn("not comparable", result["comparisons"][1]["reason"])

    def test_image_explanation_timeline_omits_changed_prediction_maps(self):
        tree = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        dummy = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "image_shape": [1, 1], "trusted_model_files": True}).encode()
        project = self.store.create_project(name="Image classes", task="classification", dataset=self.dataset, manifest=manifest, model=("dummy.joblib", model_bytes(dummy)))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(tree)))
        explanation = ([[[1.0]]] * 8, {"method": "pixel_occlusion", "label": "Pixel occlusion", "note": "Fixture"})
        with patch("xai_regression.projects._model_explanations", return_value=explanation):
            result = self.store.explanation_timeline(project["id"])
        self.assertEqual(result["comparisons"][1]["same_prediction"], 4)
        self.assertEqual(result["comparisons"][1]["full_prediction_agreement"], 4)
        self.assertEqual(result["comparisons"][1]["full_prediction_count"], 8)
        self.assertEqual(result["comparisons"][1]["comparable"], 4)
        self.assertEqual(result["comparisons"][1]["similarities"][4:], [None] * 4)

    def test_image_map_is_bounded_and_rejects_invalid_values(self):
        self.assertEqual(_small_image_map([[1.0, 2.0], [3.0, 4.0]]), [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(len(_small_image_map([[1.0] * 28 for _ in range(28)])), 8)
        self.assertIsNone(_small_image_map([[float("nan")]]))
        self.assertEqual(len(_display_image_map([[1.0] * 32 for _ in range(32)])), 32)
        self.assertEqual(len(_display_image_map([[1.0] * 64 for _ in range(64)])), 32)
        self.assertIsNone(_display_image_map([[float("nan")]]))

    def test_backup_rejects_changed_model_without_creating_project(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset, manifest=self.manifest, model=("baseline.joblib", model_bytes(baseline)))
        original = self.store.export_project(project["id"])
        tampered = BytesIO()
        with ZipFile(BytesIO(original)) as source, ZipFile(tampered, "w") as target:
            for name in source.namelist():
                target.writestr(name, b"changed" if name == "v1.joblib" else source.read(name))
        destination = ProjectStore(self.root / "restore-destination")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            destination.import_project(tampered.getvalue())
        self.assertEqual(destination.list_projects(), [])

    def test_persistent_failures_include_unchanged_wrong_predictions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Recurring errors", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(baseline)))
        result = ProjectStore(self.root).compare(project["id"])
        self.assertEqual(result["sample_change_total"], 0)
        self.assertEqual(result["persistent_failure_total"], 4)
        self.assertEqual(result["persistent_failures"][0], {"sample_id": "case-4", "actual": "1", "predictions": ["0", "0"]})

    def test_projects_are_isolated_and_bad_version_is_not_saved(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        first = self.store.create_project(name="Melissa", task="classification", dataset=self.dataset, manifest=self.manifest, model=("base.joblib", model_bytes(baseline)))
        second = self.store.create_project(name="Other", task="classification", dataset=self.dataset, manifest=self.manifest, model=("base.joblib", model_bytes(baseline)))
        bad = DummyClassifier(strategy="most_frequent").fit(pd.DataFrame({"other": [0, 1], "extra": [0, 1]}), [0, 1])
        with self.assertRaisesRegex(ValueError, "expects 2 features"):
            self.store.add_version(first["id"], ("bad.joblib", model_bytes(bad)))
        self.assertEqual(len(self.store.get_project(first["id"])["versions"]), 1)
        self.assertEqual(len(self.store.get_project(second["id"])["versions"]), 1)
        with self.assertRaisesRegex(ValueError, "Invalid project ID"):
            self.store.get_project("../elsewhere")

    def test_tenth_version_compares_with_all_nine_earlier_versions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Timeline", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        for number in range(2, 10):
            self.store.add_version(project["id"], (f"v{number}.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("v10.joblib", model_bytes(candidate)))
        report = ProjectStore(self.root).compare(project["id"])
        self.assertEqual(report["target_version"], 10)
        self.assertEqual(len(report["comparisons"]), 9)
        self.assertTrue(all(item["improved"] == 4 and item["regressed"] == 0 for item in report["comparisons"]))
        self.assertEqual(len(report["adjacent_changes"]), 9)
        self.assertTrue(all(item["improved"] == 0 and item["regressed"] == 0 for item in report["adjacent_changes"][:-1]))
        self.assertEqual(report["adjacent_changes"][-1]["improved"], 4)
        self.assertEqual(report["adjacent_changes"][-1]["target_version"], 10)
        self.assertEqual(len(report["class_trends"]["1"]), 10)

    def test_pair_detail_reads_saved_classification_predictions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Pair", task="classification", dataset=self.dataset, manifest=self.manifest, model=("baseline.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(candidate)))
        result = ProjectStore(self.root).compare_pair(project["id"], 1)
        self.assertEqual(result["against_version"]["filename"], "baseline.joblib")
        self.assertEqual(result["target_version"]["filename"], "tree.joblib")
        self.assertEqual(result["summary"], {"improved": 4, "regressed": 0, "prediction_agreement": 0.5})
        self.assertEqual(result["paired_evidence"]["p_value"], 0.125)
        self.assertEqual(result["slices"][1]["holm_p"], 0.25)
        self.assertEqual(ProjectStore(self.root).compare(project["id"])["comparisons"][0]["holm_p"], 0.125)
        self.assertEqual(result["class_changes"][1]["change"], 1.0)
        self.assertEqual(result["sample_change_total"], 4)
        self.assertEqual(result["sample_changes"][0]["transition"], "wrong_to_correct")
        reverse = self.store.compare_pair(project["id"], 2, target=1)
        self.assertEqual(reverse["summary"]["improved"], 0)
        self.assertEqual(reverse["summary"]["regressed"], 4)
        self.assertEqual(reverse["sample_changes"][0]["transition"], "correct_to_wrong")
        with self.assertRaisesRegex(ValueError, "different saved versions"):
            self.store.compare_pair(project["id"], 2)

    def test_pair_detail_can_inspect_two_historical_versions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="History", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("v2.joblib", model_bytes(candidate)))
        self.store.add_version(project["id"], ("v3.joblib", model_bytes(baseline)))
        steps = self.store.compare(project["id"])["adjacent_changes"]
        self.assertEqual([(item["improved"], item["regressed"]) for item in steps], [(4, 0), (0, 4)])
        historical = self.store.compare_pair(project["id"], 1, target=2)
        self.assertEqual(historical["target_version"]["number"], 2)
        self.assertEqual(historical["summary"]["improved"], 4)
        self.assertEqual(historical["summary"]["regressed"], 0)
        later = self.store.compare_pair(project["id"], 2, target=3)
        self.assertEqual(later["summary"]["improved"], 0)
        self.assertEqual(later["summary"]["regressed"], 4)

    def test_pair_detail_filters_and_pages_changed_samples(self):
        frame = pd.DataFrame({"sample_id": [f"case-{i}" for i in range(240)], "x": [0] * 120 + [1] * 120, "target": [0] * 120 + [1] * 120})
        features = frame[["x"]]
        baseline = DecisionTreeClassifier(random_state=1).fit(features, frame["target"])
        candidate = DummyClassifier(strategy="most_frequent").fit(features, frame["target"])
        project = self.store.create_project(name="Paged", task="classification", dataset=("samples.csv", frame.to_csv(index=False).encode()), manifest=self.manifest, model=("tree.joblib", model_bytes(baseline)))
        self.store.add_version(project["id"], ("dummy.joblib", model_bytes(candidate)))
        first = self.store.compare_pair(project["id"], 1, status="correct_to_wrong", class_label="1")
        self.assertEqual(first["summary"]["regressed"], 120)
        self.assertEqual(first["sample_change_total"], 120)
        self.assertEqual(first["unfiltered_sample_change_total"], 120)
        self.assertEqual(len(first["sample_changes"]), 100)
        self.assertTrue(first["has_more_samples"])
        second = self.store.compare_pair(project["id"], 1, status="correct_to_wrong", class_label="1", offset=100)
        self.assertEqual(len(second["sample_changes"]), 20)
        self.assertFalse(second["has_more_samples"])
        self.assertEqual(second["sample_changes"][0]["sample_id"], "case-220")
        self.assertEqual(first["paired_evidence"], second["paired_evidence"])
        self.assertEqual(self.store.compare_pair(project["id"], 1, status="wrong_to_correct")["sample_change_total"], 0)
        with self.assertRaisesRegex(ValueError, "Unknown actual class"):
            self.store.compare_pair(project["id"], 1, class_label="missing")

    def test_saved_images_follow_changed_samples(self):
        image = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p4QAAAAASUVORK5CYII=")
        frame = self.frame.assign(image_filename=[f"images/{sample_id}.png" for sample_id in self.frame.sample_id])
        dataset = ("samples.csv", frame.to_csv(index=False).encode())
        manifest = json.dumps({"task": "classification", "label_column": "target", "id_column": "sample_id", "image_column": "image_filename", "feature_columns": ["x"], "trusted_model_files": True}).encode()
        archive_bytes = BytesIO()
        with ZipFile(archive_bytes, "w") as archive:
            for filename in frame.image_filename:
                archive.writestr(filename, image)
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Images", task="classification", dataset=dataset, manifest=manifest, model=("baseline.joblib", model_bytes(baseline)), images=("images.zip", archive_bytes.getvalue()))
        self.store.add_version(project["id"], ("tree.joblib", model_bytes(candidate)))
        reopened = ProjectStore(self.root)
        detail = reopened.compare_pair(project["id"], 1)
        self.assertTrue(detail["has_images"])
        sample_id = detail["sample_changes"][0]["sample_id"]
        self.assertEqual(reopened.get_sample_image(project["id"], sample_id), ("image/png", image))
        self.assertTrue(reopened.review_cases(project["id"], category="improved")["cases"][0]["has_image"])
        self.assertTrue(reopened.sample_history(project["id"], sample_id)["has_image"])
        self.assertTrue(reopened.cohort_insights(project["id"], class_label="1")["cases"][0]["has_image"])
        with self.assertRaisesRegex(ValueError, "Sample not found"):
            reopened.get_sample_image(project["id"], "unknown")
        partial_frame = frame.copy()
        partial_frame.loc[0, "image_filename"] = ""
        partial_dataset = ("samples.csv", partial_frame.to_csv(index=False).encode())
        partial_project = self.store.create_project(name="Partial images", task="classification", dataset=partial_dataset, manifest=manifest, model=("baseline.joblib", model_bytes(baseline)), images=("images.zip", archive_bytes.getvalue()))
        with self.assertRaisesRegex(ValueError, "Sample not found"):
            self.store.get_sample_image(partial_project["id"], "case-0")
        missing_archive = BytesIO()
        with ZipFile(missing_archive, "w") as archive:
            archive.writestr("images/case-0.png", image)
        with self.assertRaisesRegex(ValueError, "missing a CSV-referenced image"):
            self.store.create_project(name="Missing", task="classification", dataset=dataset, manifest=manifest, model=("baseline.joblib", model_bytes(baseline)), images=("images.zip", missing_archive.getvalue()))

    def test_imports_ordered_history_then_adds_next_model(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(
            name="Timeline", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)),
            history_models=[("v2.joblib", model_bytes(candidate)), ("v3.joblib", model_bytes(baseline))],
        )
        self.assertEqual([version["filename"] for version in project["versions"]], ["v1.joblib", "v2.joblib", "v3.joblib"])
        self.assertEqual([version["metrics"]["accuracy"] for version in project["versions"]], [0.5, 1.0, 0.5])
        self.store.add_version(project["id"], ("v4.joblib", model_bytes(candidate)))
        reopened = ProjectStore(self.root)
        self.assertEqual(len(reopened.compare(project["id"])["comparisons"]), 3)
        self.assertEqual(reopened.compare_pair(project["id"], 3)["summary"]["improved"], 4)

    def test_selected_baseline_persists_per_project_after_new_versions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        first = self.store.create_project(
            name="First", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)),
            history_models=[("v2.joblib", model_bytes(candidate)), ("v3.joblib", model_bytes(baseline))],
        )
        second = self.store.create_project(
            name="Second", task="classification", dataset=self.dataset,
            manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)),
        )
        self.assertEqual(first["baseline_version"], 1)
        self.assertEqual(self.store.set_baseline(first["id"], 2)["baseline_version"], 2)
        with self.assertRaisesRegex(ValueError, "earlier than the latest"):
            self.store.set_baseline(first["id"], 3)
        with self.assertRaisesRegex(ValueError, "earlier than the latest"):
            self.store.set_baseline(first["id"], 0)
        self.store.add_version(first["id"], ("v4.joblib", model_bytes(candidate)))
        reopened = ProjectStore(self.root)
        self.assertEqual(reopened.compare(first["id"])["project"]["baseline_version"], 2)
        self.assertEqual(reopened.get_project(second["id"])["baseline_version"], 1)

    def test_version_notes_persist_without_changing_saved_predictions(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        project = self.store.create_project(name="Notes", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        original = self.store.compare(project["id"])
        updated = self.store.set_version_note(project["id"], 1, "  Initial model  ")
        self.assertEqual(updated["versions"][0]["note"], "Initial model")
        reopened = ProjectStore(self.root)
        self.assertEqual(reopened.get_project(project["id"])["versions"][0]["note"], "Initial model")
        self.assertEqual(reopened.compare(project["id"])["project"]["versions"][0]["metrics"], original["project"]["versions"][0]["metrics"])
        reopened.add_version(project["id"], ("v2.joblib", model_bytes(baseline)))
        self.assertEqual(reopened.get_project(project["id"])["versions"][0]["note"], "Initial model")
        self.assertEqual(reopened.set_version_note(project["id"], 1, "")["versions"][0]["note"], "")
        with self.assertRaisesRegex(ValueError, "saved version"):
            reopened.set_version_note(project["id"], 3, "Future")
        with self.assertRaisesRegex(ValueError, "240 printable"):
            reopened.set_version_note(project["id"], 1, "x" * 241)

    def test_adds_multiple_versions_and_compares_last_with_all_earlier(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        project = self.store.create_project(name="Batch", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        updated = self.store.add_versions(project["id"], [
            ("v2.joblib", model_bytes(candidate)),
            ("v3.joblib", model_bytes(baseline)),
            ("v4.joblib", model_bytes(candidate)),
        ])
        self.assertEqual([item["filename"] for item in updated["versions"]], ["v1.joblib", "v2.joblib", "v3.joblib", "v4.joblib"])
        report = ProjectStore(self.root).compare(project["id"])
        self.assertEqual(report["target_version"], 4)
        self.assertEqual(len(report["comparisons"]), 3)
        self.assertEqual([item["improved"] for item in report["comparisons"]], [4, 0, 4])

    def test_incompatible_model_rolls_back_entire_new_batch(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        candidate = DecisionTreeClassifier(random_state=1).fit(self.features, self.labels)
        incompatible = DummyClassifier(strategy="most_frequent").fit(pd.DataFrame({"a": [0, 1], "b": [0, 1]}), [0, 1])
        project = self.store.create_project(name="Batch", task="classification", dataset=self.dataset, manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)))
        with self.assertRaisesRegex(ValueError, "expects 2 features"):
            self.store.add_versions(project["id"], [
                ("v2.joblib", model_bytes(candidate)),
                ("bad.joblib", model_bytes(incompatible)),
            ])
        self.assertEqual(len(self.store.get_project(project["id"])["versions"]), 1)
        self.assertFalse((self.root / project["id"] / "v2.joblib").exists())
        with self.assertRaisesRegex(ValueError, "at least one model"):
            self.store.add_versions(project["id"], [])

    def test_failed_history_import_leaves_no_partial_project(self):
        baseline = DummyClassifier(strategy="most_frequent").fit(self.features, self.labels)
        incompatible = DummyClassifier(strategy="most_frequent").fit(pd.DataFrame({"a": [0, 1], "b": [0, 1]}), [0, 1])
        with self.assertRaisesRegex(ValueError, "expects 2 features"):
            self.store.create_project(
                name="Broken", task="classification", dataset=self.dataset,
                manifest=self.manifest, model=("v1.joblib", model_bytes(baseline)),
                history_models=[("bad.joblib", model_bytes(incompatible))],
            )
        self.assertEqual(self.store.list_projects(), [])

    def test_regression_timeline_uses_saved_dataset(self):
        frame = pd.DataFrame({"sample_id": ["a", "b", "c"], "x": [1, 2, 3], "target": [2.0, 3.0, 4.0]})
        manifest = json.dumps({"task": "regression", "label_column": "target", "id_column": "sample_id", "feature_columns": ["x"], "trusted_model_files": True}).encode()
        model = DummyRegressor(strategy="mean").fit(frame[["x"]], frame["target"])
        project = self.store.create_project(name="Regression", task="regression", dataset=("data.csv", frame.to_csv(index=False).encode()), manifest=manifest, model=("mean.joblib", model_bytes(model)))
        self.assertEqual(project["versions"][0]["metrics"]["mae"], 2 / 3)
        self.assertEqual(self.store.compare(project["id"])["sample_changes"][0]["sample_id"], "a")
        improved = DummyRegressor(strategy="constant", constant=4.0).fit(frame[["x"]], frame["target"])
        self.store.add_version(project["id"], ("constant.joblib", model_bytes(improved)))
        step = self.store.compare(project["id"])["adjacent_changes"][0]
        self.assertEqual((step["improved"], step["regressed"]), (1, 2))
        self.assertAlmostEqual(step["mae_change"], 1 / 3)
        detail = ProjectStore(self.root).compare_pair(project["id"], 1)
        self.assertEqual(detail["summary"], {"improved": 1, "regressed": 2})
        self.assertAlmostEqual(detail["paired_evidence"]["metric_change"], step["mae_change"])
        trends = self.store.compare(project["id"])["target_trends"]
        self.assertEqual([(item["id"], item["count"]) for item in trends],
                         [("low", 1), ("middle", 1), ("high", 1)])
        self.assertEqual([point["mae"] for point in trends[-1]["points"]], [1.0, 0.0])
        high = self.store.compare_pair(project["id"], 1, target_slice="high")
        self.assertEqual(high["sample_change_total"], 1)
        self.assertEqual(high["sample_changes"][0]["sample_id"], "c")
        self.assertEqual(high["paired_evidence"], detail["paired_evidence"])
        handler_type = _handler_class(self.root / "unused.json", [], None, None, self.store)
        route = handler_type.__new__(handler_type)
        route.path = f"/api/projects/{project['id']}/pair?against=1&target_slice=high"
        route.wfile = BytesIO()
        route.send_response = MagicMock()
        route.send_header = MagicMock()
        route.end_headers = MagicMock()
        route.do_GET()
        route.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(route.wfile.getvalue())["sample_changes"][0]["sample_id"], "c")
        with self.assertRaisesRegex(ValueError, "Unknown target range"):
            self.store.compare_pair(project["id"], 1, target_slice="missing")
        self.assertEqual(detail["sample_change_total"], 3)
        self.assertEqual(detail["sample_changes"][0]["sample_id"], "a")
        self.assertEqual(detail["sample_changes"][0]["error_change"], 1.0)
        trace = ProjectStore(self.root).sample_history(project["id"], "a")
        self.assertEqual([point["prediction"] for point in trace["history"]], [3.0, 4.0])
        self.assertEqual([point["absolute_error"] for point in trace["history"]], [1.0, 2.0])
        self.assertEqual(trace["history"][1]["error_change"], 1.0)
        cohorts = ProjectStore(self.root).cohort_insights(project["id"], status="behind_sample_best")
        self.assertEqual(cohorts["counts"], {"behind_sample_best": 2, "latest_sample_best": 1})
        self.assertEqual(cohorts["total"], 2)
        self.assertEqual(cohorts["cases"][0]["sample_id"], "a")
        self.assertEqual(cohorts["cases"][0]["best_version"], 1)
        self.assertAlmostEqual(cohorts["mean_gap_to_sample_best"], 2 / 3)
        self.assertEqual([(point["behind_best_so_far"], point["at_best_so_far"])
                          for point in cohorts["trajectory"]], [(0, 3), (2, 1)])
        self.assertAlmostEqual(cohorts["trajectory"][1]["mean_gap_to_best_so_far"], 2 / 3)
        self.assertEqual(len(self.store.export_cohort_csv(project["id"], status="behind_sample_best").decode("utf-8-sig").splitlines()), 3)
        with self.assertRaisesRegex(ValueError, "only available for classification"):
            self.store.cohort_insights(project["id"], class_label="1")
        self.assertEqual(self.store.compare_pair(project["id"], 1, status="improved")["sample_change_total"], 1)
        self.assertEqual(self.store.compare_pair(project["id"], 1, status="worsened")["sample_change_total"], 2)
        with self.assertRaisesRegex(ValueError, "only available for classification"):
            self.store.compare_pair(project["id"], 1, class_label="a")
        self.store.add_version(project["id"], ("mean-again.joblib", model_bytes(model)))
        tied = self.store.cohort_insights(project["id"], status="latest_sample_best")
        self.assertEqual(tied["total"], 2)
        self.assertTrue(all(item["best_version"] == 3 for item in tied["cases"]))
        unstable = self.store.cohort_insights(project["id"], pattern="unstable")
        self.assertEqual(unstable["total"], 3)
        self.assertEqual(unstable["stability"], {"unstable": 3, "stable": 0, "selected_unstable": 3, "selected_stable": 0})
        self.assertTrue(all(item["direction_changes"] == 1 for item in unstable["cases"]))
        self.assertEqual(self.store.cohort_insights(project["id"], pattern="stable")["total"], 0)
        self.assertEqual(len(self.store.export_cohort_csv(project["id"], pattern="unstable").decode("utf-8-sig").splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
