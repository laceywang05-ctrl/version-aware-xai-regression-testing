from io import BytesIO
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from xai_regression.regression_comparison import (
    compare_regression_upload_payloads,
    compare_regressors,
    parse_regression_manifest,
    summarize_regression_upload_models,
    validate_regression_upload_models,
)


class StubRegressor:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, features):
        return self.predictions


class BadShapeRegressor:
    def predict(self, features):
        return np.asarray([1.0])


class RegressionComparisonTests(unittest.TestCase):
    def test_overview_rejects_nonfinite_labels_and_predictions(self):
        manifest = json.dumps({
            "task": "regression", "label_column": "target",
            "feature_columns": ["x"], "trusted_model_files": True,
        }).encode()
        def serialized(model):
            buffer = BytesIO()
            joblib.dump(model, buffer)
            return buffer.getvalue()

        good = ("good.joblib", serialized(StubRegressor([1.0, 2.0])))
        bad = ("bad.joblib", serialized(StubRegressor([1.0, float("nan")])))
        dataset = ("samples.csv", b"x,target\n0,1\n1,2\n")
        with self.assertRaisesRegex(ValueError, "bad.joblib predictions must contain only finite"):
            summarize_regression_upload_models(models=[good, bad], dataset=dataset, manifest=manifest)
        with self.assertRaisesRegex(ValueError, "labels must contain only finite"):
            summarize_regression_upload_models(
                models=[good, good],
                dataset=("samples.csv", b"x,target\n0,1\n1,NaN\n"),
                manifest=manifest,
            )

    def test_manifest_requires_regression_numeric_contract(self):
        with self.assertRaisesRegex(ValueError, "task set to regression"):
            parse_regression_manifest(
                {"task": "classification", "label_column": "target", "trusted_model_files": True}
            )
        with self.assertRaisesRegex(ValueError, "trusted_model_files"):
            parse_regression_manifest({"task": "regression", "label_column": "target"})

    def test_comparison_reports_error_improvements_and_regressions(self):
        dataset = pd.DataFrame(
            {"id": ["a", "b", "c"], "x": [0.0, 1.0, 2.0], "target": [1.0, 2.0, 3.0]}
        )
        manifest = parse_regression_manifest(
            {
                "task": "regression",
                "label_column": "target",
                "id_column": "id",
                "feature_columns": ["x"],
                "trusted_model_files": True,
            }
        )

        result = compare_regressors(
            StubRegressor([1.0, 1.0, 4.0]),
            StubRegressor([1.5, 2.0, 5.0]),
            dataset,
            manifest,
        )

        self.assertEqual(result["summary"]["improved_count"], 1)
        self.assertEqual(result["summary"]["worsened_count"], 2)
        self.assertEqual(result["summary"]["unchanged_count"], 0)
        self.assertAlmostEqual(result["summary"]["v1"]["mae"], 2 / 3)
        self.assertAlmostEqual(result["summary"]["v2"]["mae"], 5 / 6)
        self.assertIn("lower", result["summary"]["mae_change_ci_95"])
        self.assertIn("upper", result["summary"]["mae_change_ci_95"])
        self.assertEqual(result["summary"]["mae_change_ci_95"]["resamples"], 5000)
        self.assertEqual(result["samples"][1]["outcome"], "improved")
        self.assertEqual(result["samples"][2]["outcome"], "worsened")

    def test_bootstrap_interval_detects_consistent_mae_improvement(self):
        dataset = pd.DataFrame({"x": [0, 1, 2, 3, 4], "target": [0, 1, 2, 3, 4]})
        manifest = parse_regression_manifest(
            {
                "task": "regression",
                "label_column": "target",
                "feature_columns": ["x"],
                "trusted_model_files": True,
            }
        )
        result = compare_regressors(
            StubRegressor([2, 3, 4, 5, 6]),
            StubRegressor([0.5, 1.5, 2.5, 3.5, 4.5]),
            dataset,
            manifest,
        )
        interval = result["summary"]["mae_change_ci_95"]
        self.assertLess(interval["upper"], 0)
        self.assertTrue(result["summary"]["mae_change_significant"])

    def test_joblib_regressors_and_csv_are_compared_in_memory(self):
        features = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
        labels = np.asarray([1.0, 3.0, 5.0, 7.0])
        model = LinearRegression().fit(features, labels)
        payload = BytesIO()
        joblib.dump(model, payload)
        manifest = json.dumps(
            {
                "task": "regression",
                "label_column": "target",
                "feature_columns": ["x"],
                "trusted_model_files": True,
            }
        ).encode()

        result = compare_regression_upload_payloads(
            model_v1=("v1.joblib", payload.getvalue()),
            model_v2=("v2.joblib", payload.getvalue()),
            dataset=("samples.csv", features.assign(target=labels).to_csv(index=False).encode()),
            manifest=manifest,
        )

        self.assertEqual(result["task"], "regression")
        self.assertAlmostEqual(result["summary"]["v1"]["rmse"], 0.0)
        self.assertAlmostEqual(result["summary"]["v2"]["r2"], 1.0)
        self.assertEqual(result["models"]["v1"]["filename"], "v1.joblib")
        self.assertEqual(len(result["models"]["v1"]["sha256"]), 64)
        self.assertEqual(result["artifacts"]["manifest"]["bytes"], len(manifest))
        self.assertEqual(result["feature_importance"]["evaluated_feature_count"], 1)
        self.assertEqual(result["feature_importance"]["features"][0]["feature"], "x")
        self.assertGreater(result["feature_importance"]["features"][0]["v1_importance"], 0)

        overview = summarize_regression_upload_models(
            models=[("v1.joblib", payload.getvalue()), ("v2.joblib", payload.getvalue())],
            dataset=("samples.csv", features.assign(target=labels).to_csv(index=False).encode()),
            manifest=manifest,
        )
        self.assertEqual(len(overview["models"]), 2)
        self.assertEqual(overview["models"][0]["rank"], 1)
        self.assertEqual(len(overview["models"][0]["short_sha256"]), 12)
        self.assertEqual(overview["dataset"]["filename"], "samples.csv")
        self.assertEqual(overview["best_model_index"], 0)
        self.assertEqual(len(overview["sample_comparison"]), 4)
        self.assertEqual(len(overview["sample_comparison"][0]["predictions"]), 2)
        self.assertEqual(overview["sample_comparison_total"], 4)
        self.assertEqual(overview["pairwise_error_changes"][0]["right_improved_count"], 0)

    def test_overview_prioritizes_rows_with_largest_error_disagreement(self):
        def serialized(model):
            buffer = BytesIO()
            joblib.dump(model, buffer)
            return buffer.getvalue()

        values = np.zeros(35)
        candidate = values.copy()
        candidate[34] = 10
        manifest = json.dumps({
            "task": "regression", "label_column": "target", "id_column": "id",
            "feature_columns": ["x"], "trusted_model_files": True,
        }).encode()
        dataset = pd.DataFrame({
            "id": [f"sample-{row}" for row in range(35)],
            "x": range(35), "target": values,
        })
        overview = summarize_regression_upload_models(
            models=[
                ("baseline.joblib", serialized(StubRegressor(values))),
                ("candidate.joblib", serialized(StubRegressor(candidate))),
            ],
            dataset=("samples.csv", dataset.to_csv(index=False).encode()),
            manifest=manifest,
        )

        self.assertEqual(len(overview["sample_comparison"]), 30)
        self.assertEqual(overview["sample_comparison"][0]["sample_id"], "sample-34")
        self.assertEqual(overview["sample_comparison"][0]["absolute_errors"], [0.0, 10.0])

    def test_upload_validation_reports_each_regressor(self):
        features = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
        labels = np.asarray([1.0, 2.0, 3.0])
        good_model = LinearRegression().fit(features, labels)
        good_payload = BytesIO()
        bad_payload = BytesIO()
        joblib.dump(good_model, good_payload)
        joblib.dump(BadShapeRegressor(), bad_payload)
        manifest = json.dumps(
            {
                "task": "regression",
                "label_column": "target",
                "feature_columns": ["x"],
                "trusted_model_files": True,
            }
        ).encode()

        result = validate_regression_upload_models(
            models=[
                ("good.joblib", good_payload.getvalue()),
                ("bad.joblib", bad_payload.getvalue()),
            ],
            dataset=("samples.csv", features.assign(target=labels).to_csv(index=False).encode()),
            manifest=manifest,
        )

        self.assertFalse(result["ready"])
        self.assertTrue(result["models"][0]["compatible"])
        self.assertEqual(result["models"][0]["model_type"], "LinearRegression")
        self.assertFalse(result["models"][1]["compatible"])
        self.assertIn("one numeric prediction", result["models"][1]["message"])

    def test_upload_validation_explains_regressor_feature_count_mismatch(self):
        training = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [2.0, 1.0, 0.0]})
        model = LinearRegression().fit(training, [1.0, 2.0, 3.0])
        buffer = BytesIO()
        joblib.dump(model, buffer)
        manifest = json.dumps({
            "task": "regression", "label_column": "target",
            "feature_columns": ["x"], "trusted_model_files": True,
        }).encode()
        result = validate_regression_upload_models(
            models=[("first.joblib", buffer.getvalue()), ("second.joblib", buffer.getvalue())],
            dataset=("samples.csv", training.assign(target=[1.0, 2.0, 3.0]).to_csv(index=False).encode()),
            manifest=manifest,
        )
        self.assertFalse(result["ready"])
        self.assertTrue(all("expects 2 features" in item["message"] for item in result["models"]))


if __name__ == "__main__":
    unittest.main()
