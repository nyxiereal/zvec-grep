"""Offline regression checks for evidence integrity and comparison semantics."""

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("pdf_quality_run", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.args = SimpleNamespace(baseline_dir=self.root / "baseline", candidate_dir=self.root / "candidate",
                                    output_dir=self.root / "comparison")
        self.base = {
            "build": {"source_commit": "base"}, "complete": True,
            "harness_sha256": "same-harness", "environment": {"device": "cpu"},
            "model_files": {"layout.onnx": "same-model"},
            "protocol": {"warmup": "Warmup excluded.", "conversion_time": "Conversion only.",
                         "process_time": "All subprocesses including failures."},
            "suites": {},
        }
        for suite in runner.SUITES:
            self.base["suites"][suite] = {
                "manifest_sha256": "same-data", "adapter_sha256": "same-adapter", "expected": 1,
                "documents": [{"id": "sample", "input_sha256": "same-input", "success": True,
                               "prediction_sha256": "same-prediction"}],
                "succeeded": 1, "failed": 0, "conversion_seconds": 0.1,
                "conversion_timed_documents": 1, "process_wall_seconds": 0.2,
                "scoring_wall_seconds": 0.3,
                "scoring": {"status": "complete", "metrics": {
                    "nid_mean": {"value": 0.75, "count": 1},
                    "teds_mean": {"value": None, "count": 0},
                }},
            }
            scoring = self.base["suites"][suite]["scoring"]
            if suite == "readoc":
                scoring.update(samples_expected=1, samples_scored=1, missing_predictions=0)
            else:
                scoring.update(documents=1, scored_documents=1, missing_predictions_count=0)
        self.head = deepcopy(self.base)
        self.head["build"]["source_commit"] = "head"

    def compare(self):
        runner.write_json(self.args.baseline_dir / "summary.json", self.base)
        runner.write_json(self.args.candidate_dir / "summary.json", self.head)
        with redirect_stdout(io.StringIO()):
            return runner.compare(self.args)

    def test_official_names_denominators_nulls_and_deltas_are_preserved(self):
        self.head["suites"]["opendataloader"]["scoring"]["metrics"]["nid_mean"]["value"] = 0.875
        self.assertEqual(self.compare(), 0)
        result = runner.read_json(self.args.output_dir / "comparison.json")
        metrics = result["suites"]["opendataloader"]["metrics"]
        self.assertEqual(set(metrics), {"nid_mean", "teds_mean"})
        self.assertEqual(metrics["nid_mean"], {
            "baseline": {"value": 0.75, "count": 1},
            "candidate": {"value": 0.875, "count": 1}, "delta": 0.125,
        })
        self.assertEqual(metrics["teds_mean"], {
            "baseline": {"value": None, "count": 0},
            "candidate": {"value": None, "count": 0}, "delta": None,
        })

    def test_changed_pdf_bytes_cannot_be_compared(self):
        self.head["suites"]["readoc"]["documents"][0]["input_sha256"] = "different-input"
        with self.assertRaisesRegex(ValueError, "input changed"):
            self.compare()

    def test_changed_dataset_or_scoring_adapter_cannot_be_compared(self):
        self.head["suites"]["readoc"]["manifest_sha256"] = "different-data"
        with self.assertRaisesRegex(ValueError, "manifest_sha256"):
            self.compare()

    def test_same_missing_document_on_both_sides_is_not_complete(self):
        for report in (self.base, self.head):
            report["suites"]["readoc"]["documents"] = []
        with self.assertRaises(ValueError):
            self.compare()

    def test_duplicate_document_rows_are_rejected(self):
        self.head["suites"]["readoc"]["documents"] *= 2
        with self.assertRaises(ValueError):
            self.compare()

    def test_cropped_cached_manifest_cannot_claim_complete(self):
        # Both measured inventories can agree while the official scorer still
        # evaluates the full corpus and counts the unextracted PDFs as missing.
        for report in (self.base, self.head):
            report["suites"]["readoc"]["scoring"].update(
                samples_expected=40, samples_scored=40, missing_predictions=39)
        with self.assertRaisesRegex(ValueError, "official scorer coverage"):
            self.compare()

    def test_opendataloader_cropped_cached_manifest_cannot_claim_complete(self):
        for report in (self.base, self.head):
            report["suites"]["opendataloader"]["scoring"].update(
                documents=200, scored_documents=200, missing_predictions_count=199)
        with self.assertRaisesRegex(ValueError, "official scorer coverage"):
            self.compare()

    def test_official_scorer_missing_document_is_rejected(self):
        self.head["suites"]["readoc"]["scoring"]["samples_scored"] = 0
        with self.assertRaisesRegex(ValueError, "official scorer coverage"):
            self.compare()

    def test_opendataloader_scorer_missing_document_is_rejected(self):
        self.head["suites"]["opendataloader"]["scoring"]["scored_documents"] = 0
        with self.assertRaisesRegex(ValueError, "official scorer coverage"):
            self.compare()

    def test_unreported_missing_readoc_prediction_is_rejected(self):
        self.head["suites"]["readoc"]["scoring"]["missing_predictions"] = 1
        with self.assertRaisesRegex(ValueError, "missing predictions differ"):
            self.compare()

    def test_unreported_missing_opendataloader_prediction_is_rejected(self):
        self.head["suites"]["opendataloader"]["scoring"]["missing_predictions_count"] = 1
        with self.assertRaisesRegex(ValueError, "missing predictions differ"):
            self.compare()

    def test_missing_official_scores_cannot_claim_complete(self):
        self.head["suites"]["readoc"]["scoring"] = None
        self.assertEqual(self.compare(), 1)
        self.assertFalse(runner.read_json(self.args.output_dir / "comparison.json")["complete"])

    def test_incomplete_official_scores_cannot_claim_complete(self):
        self.head["suites"]["readoc"]["scoring"]["status"] = "failed"
        self.assertEqual(self.compare(), 1)
        self.assertFalse(runner.read_json(self.args.output_dir / "comparison.json")["complete"])

    def test_extraction_failure_is_retained_with_a_downloadable_diff(self):
        self.head["complete"] = False
        suite = self.head["suites"]["readoc"]
        suite.update(failed=1, succeeded=0, conversion_timed_documents=0, conversion_seconds=0)
        suite["scoring"]["missing_predictions"] = 1
        suite["documents"][0]["success"] = False
        suite["documents"][0].pop("prediction_sha256")
        before = self.args.baseline_dir / "readoc/predictions/sample.md"
        before.parent.mkdir(parents=True)
        before.write_text("Previously extracted text.\n", encoding="utf-8")
        self.assertEqual(self.compare(), 1)
        result = runner.read_json(self.args.output_dir / "comparison.json")
        changes = result["suites"]["readoc"]["changes"]
        self.assertEqual(len(changes), 1)
        self.assertFalse(changes[0]["candidate_success"])
        self.assertIn("-Previously extracted text.", (self.args.output_dir / changes[0]["diff"]).read_text())


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pdf = self.root / "sample.pdf"
        self.pdf.write_bytes(b"%PDF test input")
        self.sample = {"id": "sample", "pdf": self.pdf, "pdf_sha256": runner.sha256(self.pdf)}

    def test_modified_pdf_is_rejected_before_extraction(self):
        self.pdf.write_bytes(b"Different PDF bytes")
        with patch.object(runner.subprocess, "run") as process:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                runner.extract(self.root / "binary", self.sample, self.root / "modified", {}, 1)
        process.assert_not_called()

    def test_timeout_retains_failed_document_and_wall_time(self):
        output = self.root / "timeout"
        with patch.object(runner.subprocess, "run", side_effect=subprocess.TimeoutExpired("extractor", 1)):
            row = runner.extract(self.root / "binary", self.sample, output, {}, 1)
        self.assertFalse(row["success"])
        self.assertIsNone(row["returncode"])
        self.assertNotIn("conversion_seconds", row)
        self.assertGreaterEqual(row["process_wall_seconds"], 0)
        self.assertEqual(runner.read_json(output / "record.json")["id"], "sample")
        self.assertTrue((output / "process.log").is_file())

    def test_zero_exit_without_required_output_is_failure(self):
        with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            row = runner.extract(self.root / "binary", self.sample, self.root / "empty", {}, 1)
        self.assertFalse(row["success"])
        self.assertNotIn("prediction_sha256", row)


if __name__ == "__main__":
    unittest.main()
