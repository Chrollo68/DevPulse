"""Privacy checks and smoke tests for the saved prediction pipeline."""

import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.data import (
    METRICS_DIR,
    MODEL_DIR,
    MODEL_NAMES,
    _resolve_experiment_dataset_path,
    load_phase2_outputs,
    load_responses,
)
from app.dataset_explorer import aggregate_question, serialize_aggregate_export
from src.data_loader import (
    GENUINE_SOURCE,
    SOURCE_COLUMN,
    SYNTHETIC_SOURCE,
    TARGET_COLUMN,
    dataset_sha256,
)
from src.survey_storage import (
    ALL_QUESTION_SPECS,
    EXPECTED_COLUMNS,
    save_questionnaire_response,
    validate_questionnaire_submission,
)


ROOT = Path(__file__).resolve().parents[1]


def _sample_questionnaire_payload():
    payload = {}
    for spec in ALL_QUESTION_SPECS:
        if spec.kind == "single":
            payload[spec.column] = spec.options[0]
        elif spec.kind == "multi":
            payload[spec.column] = [spec.options[0], spec.options[-1]]
        elif spec.kind == "scale":
            payload[spec.column] = spec.max_value
        elif spec.kind == "text":
            payload[spec.column] = "Sample research response for {}".format(
                spec.column.split(".", 1)[0]
            )
    return payload


class ResearchAppTests(unittest.TestCase):
    def test_dataset_sha256_is_stable_across_csv_line_endings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lf_path = Path(tmpdir) / "dataset-lf.csv"
            crlf_path = Path(tmpdir) / "dataset-crlf.csv"
            lf_path.write_bytes(b"feature,target\nalpha,yes\n")
            crlf_path.write_bytes(b"feature,target\r\nalpha,yes\r\n")
            self.assertEqual(dataset_sha256(lf_path), dataset_sha256(crlf_path))

            changed_path = Path(tmpdir) / "dataset-changed.csv"
            changed_path.write_bytes(b"feature,target\nalpha,no\n")
            self.assertNotEqual(
                dataset_sha256(lf_path), dataset_sha256(changed_path)
            )

    def test_experiment_dataset_path_resolves_posix_and_windows_separators(self):
        expected = ROOT / "data" / "processed" / "synthetic_responses.csv"
        for configured_path in (
            "data/processed/synthetic_responses.csv",
            "data\\processed\\synthetic_responses.csv",
        ):
            with self.subTest(configured_path=configured_path):
                self.assertEqual(
                    _resolve_experiment_dataset_path(configured_path),
                    expected.resolve(),
                )

        with self.assertRaises(ValueError):
            _resolve_experiment_dataset_path("../processed/synthetic_responses.csv")

    def test_dashboard_source_contains_no_private_classification_labels(self):
        source_files = [ROOT / "app.py", *sorted((ROOT / "app").glob("*.py"))]
        source = "\n".join(path.read_text(encoding="utf-8") for path in source_files)
        for term in ("genuine", "synthetic", "response_source"):
            self.assertNotIn(term, source.lower())

    def test_public_view_excludes_metadata_and_free_text(self):
        public_records, feature_reference = load_responses()
        self.assertGreaterEqual(len(public_records), 200)
        self.assertNotIn(SOURCE_COLUMN, public_records.columns)
        self.assertNotIn("Timestamp", public_records.columns)
        self.assertFalse(any(column.startswith(("37.", "38.")) for column in public_records))
        self.assertTrue(all(column.split(".", 1)[0].isdigit() for column in public_records))
        self.assertIn(SOURCE_COLUMN, feature_reference.columns)

    def test_download_contains_only_suppressed_aggregates(self):
        public_records, _ = load_responses()
        question = (
            "32. Compared with coding without AI, how would you rate your "
            "productivity when using AI coding agents?"
        )
        aggregates = aggregate_question(public_records, question)
        exported = pd.read_csv(
            io.BytesIO(serialize_aggregate_export(aggregates, question))
        )
        self.assertEqual(
            list(exported.columns),
            ["Question", "Response category", "Count", "Percent"],
        )
        self.assertTrue(exported["Count"].ge(5).all())
        self.assertNotIn(SOURCE_COLUMN, exported.columns)
        self.assertNotIn("Timestamp", exported.columns)
        self.assertNotIn("respondent", " ".join(exported.columns).lower())

    def test_model_evaluation_loads_the_saved_comparison_and_reports(self):
        comparison, config, reports = load_phase2_outputs()
        original = pd.read_csv(METRICS_DIR / "model_comparison.csv")
        pd.testing.assert_frame_equal(comparison, original)
        self.assertEqual(set(reports), set(MODEL_NAMES))
        self.assertEqual(config["test_rows"], 38)

    def test_saved_pipeline_predicts_from_its_exact_feature_schema(self):
        artifact = joblib.load(MODEL_DIR / "logistic_regression.joblib")
        _, config, _ = load_phase2_outputs()
        experiment_input = (ROOT / config["dataset_path"]).resolve()
        synthetic = pd.read_csv(experiment_input)
        features = synthetic.loc[[0], artifact["feature_columns"]]
        prediction = artifact["model"].predict(features)
        probabilities = artifact["model"].predict_proba(features)
        self.assertEqual(len(artifact["feature_columns"]), 31)
        self.assertEqual(artifact["target_column"], TARGET_COLUMN)
        self.assertEqual(artifact["training_provenance"], SYNTHETIC_SOURCE)
        self.assertEqual(len(prediction), 1)
        self.assertEqual(probabilities.shape[1], len(artifact["model"].classes_))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)

    def test_questionnaire_validation_and_csv_storage(self):
        _, incomplete_errors = validate_questionnaire_submission({})
        self.assertEqual(len(incomplete_errors), 38)

        payload = _sample_questionnaire_payload()
        normalized, errors = validate_questionnaire_submission(payload)
        self.assertEqual(errors, [])
        self.assertEqual(len(normalized), 38)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_processed = Path(tmpdir)
            for filename in ("all_responses.csv", "genuine_responses.csv"):
                shutil.copy2(
                    ROOT / "data" / "processed" / filename,
                    tmp_processed / filename,
                )

            receipt = save_questionnaire_response(payload, processed_dir=tmp_processed)
            self.assertEqual(receipt["total_records"], 201)
            self.assertEqual(receipt["submitted_records"], 1)

            all_df = pd.read_csv(tmp_processed / "all_responses.csv", encoding="utf-8")
            genuine_df = pd.read_csv(tmp_processed / "genuine_responses.csv", encoding="utf-8")
            submissions_df = pd.read_csv(tmp_processed / "user_submissions.csv", encoding="utf-8")

            self.assertEqual(len(all_df), 201)
            self.assertEqual(len(genuine_df), 12)
            self.assertEqual(len(submissions_df), 1)
            self.assertEqual(tuple(submissions_df.columns), EXPECTED_COLUMNS)
            self.assertEqual(submissions_df.iloc[0][SOURCE_COLUMN], GENUINE_SOURCE)
            self.assertEqual(
                submissions_df.iloc[0]["3. Which programming areas do you have experience with?"],
                "Web Development, Other",
            )

    def test_all_eight_tabs_render_without_internal_classifications(self):
        expected_tabs = [
            "Research overview",
            "Survey analytics",
            "Developer insights",
            "Productivity predictor",
            "Model evaluation",
            "Aggregate data explorer",
            "Survey questionnaire",
            "Methodology & limitations",
        ]
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.sidebar), 0)
        self.assertEqual([tab.label for tab in app.tabs], expected_tabs)

        visible_text = "\n".join(
            str(element.value)
            for name in (
                "markdown",
                "title",
                "header",
                "subheader",
                "caption",
                "info",
                "warning",
                "error",
                "metric",
                "radio",
                "selectbox",
                "multiselect",
                "text_input",
                "text_area",
                "button",
                "download_button",
                "dataframe",
            )
            for element in getattr(app, name, [])
            if hasattr(element, "value")
        ).lower()
        for term in ("genuine", "synthetic", "response_source"):
            self.assertNotIn(term, visible_text)

        predictor_feature_widgets = [
            widget
            for widget_list in (app.selectbox, app.text_input, app.number_input)
            for widget in widget_list
            if str(widget.key).startswith("prediction_feature_")
        ]
        self.assertEqual(len(predictor_feature_widgets), 31)

        app.button(
            key="FormSubmitter:q32_prediction_form-Generate experimental prediction"
        ).click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(item.label == "Predicted Q32 category" for item in app.metric)
        )

        # Submitting an empty questionnaire triggers validation feedback, not a crash.
        app.button(
            key="FormSubmitter:research_questionnaire_form-Submit questionnaire response"
        ).click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any("Please complete all required questions" in item.value for item in app.error)
        )

    def test_questionnaire_tab_submission_writes_to_storage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_processed = Path(tmpdir)
            for filename in ("all_responses.csv", "genuine_responses.csv"):
                shutil.copy2(
                    ROOT / "data" / "processed" / filename,
                    tmp_processed / filename,
                )

            def _save_to_tmp(payload):
                return save_questionnaire_response(payload, processed_dir=tmp_processed)

            with patch("app.questionnaire.save_questionnaire_response", side_effect=_save_to_tmp):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                for index, spec in enumerate(ALL_QUESTION_SPECS):
                    key = "questionnaire_q_{}".format(index)
                    if spec.kind == "single":
                        app.selectbox(key=key).set_value(spec.options[0])
                    elif spec.kind == "multi":
                        app.multiselect(key=key).select(spec.options[0])
                    elif spec.kind == "scale":
                        app.radio(key=key).set_value(spec.max_value)
                    elif spec.kind == "text":
                        app.text_area(key=key).input("Helpful for boilerplate")

                app.button(
                    key="FormSubmitter:research_questionnaire_form-Submit questionnaire response"
                ).click().run()

                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)
                self.assertTrue(
                    any("Thank you for participating!" in item.value for item in app.success)
                )
                saved = pd.read_csv(tmp_processed / "user_submissions.csv", encoding="utf-8")
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved.iloc[0][SOURCE_COLUMN], GENUINE_SOURCE)


if __name__ == "__main__":
    unittest.main()
