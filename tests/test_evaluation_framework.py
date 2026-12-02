import tempfile
import unittest
from pathlib import Path

from evaluation.dataset import normalize_question, validate_dataset
from evaluation.metrics import routing_metrics, strategy_metrics, paired_bootstrap_difference, paired_cost_reduction_interval
from evaluation.ml_router import extract_features, train_router
from evaluation.store import cache_get, cache_put, create_experiment, get_result, save_result


def question(**overrides):
    row = {
        "question_id": "q1", "question": "Explain Figure 2", "document_id": "paper-a",
        "category": "figure_diagram", "expected_route": "VISION_REQUIRED",
        "relevant_page_numbers": [2], "evaluation_reference": "See the diagram.",
        "evidence_refs": ["paper-a:p2"], "split": "test", "synthetic": False,
    }
    row.update(overrides)
    return row


class EvaluationFrameworkTests(unittest.TestCase):
    def test_dataset_normalizes_csv_lists_and_boolean(self):
        item = normalize_question(question(relevant_page_numbers="[2,3]", evidence_refs="paper:p2;paper:p3", synthetic="false"))
        self.assertEqual(item["relevant_page_numbers"], [2, 3])
        self.assertEqual(item["evidence_refs"], ["paper:p2", "paper:p3"])
        self.assertFalse(item["synthetic"])

    def test_dataset_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_dataset([question(), question()])

    def test_routing_metrics_report_unnecessary_vision(self):
        rows = [
            {"expected_route": "TEXT_ONLY", "selected_route": "VISION_REQUIRED"},
            {"expected_route": "VISION_REQUIRED", "selected_route": "VISION_REQUIRED"},
        ]
        metrics = routing_metrics(rows)
        self.assertEqual(metrics["n"], 2)
        self.assertEqual(metrics["unnecessary_vlm_rate"], 1.0)
        self.assertEqual(metrics["vision_route_recall"], 1.0)

    def test_cost_and_latency_metrics_are_absent_when_unmeasured(self):
        metrics = strategy_metrics([{"actual_route": "TEXT_ONLY", "latency_seconds": 1.5}])
        self.assertIsNone(metrics["total_cost_usd"])
        self.assertEqual(metrics["average_latency_seconds"], 1.5)

    def test_paired_bootstrap_requires_aligned_pairs(self):
        self.assertIsNone(paired_bootstrap_difference([1.0], [0.5]))
        interval = paired_bootstrap_difference([2.0, 3.0], [1.0, 1.0], samples=200)
        self.assertIsNotNone(interval)
        self.assertGreater(interval[0], 0)

    def test_cost_reduction_interval_uses_paired_measured_costs(self):
        interval = paired_cost_reduction_interval([1.0, 2.0, 1.5], [0.5, 1.0, 1.0], samples=300)
        self.assertIsNotNone(interval)
        self.assertGreater(interval[0], 0)

    def test_ml_features_include_text_and_visual_retrieval_signals(self):
        features = extract_features(
            "Compare Figure 2 with the chart",
            [{"document": "text", "distance": 0.2}],
            [{"distance": 0.1, "metadata": {"image_path": "page.jpg"}}],
        )
        self.assertEqual(len(features), 14)
        self.assertEqual(features[2], 1.0)
        self.assertEqual(features[9], 1)
        self.assertAlmostEqual(features[11], 0.9)
        self.assertEqual(features[-1], 1.0)

    def test_ml_training_rejects_document_leakage_before_loading_xgboost(self):
        rows = [
            question(question_id="d1", document_id="shared", split="development", expected_route="TEXT_ONLY"),
            question(question_id="d2", document_id="paper-b", split="development", expected_route="VISION_REQUIRED"),
            question(question_id="v1", document_id="shared", split="validation"),
            question(question_id="t1", document_id="paper-c", split="test"),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "Document leakage"):
                train_router(rows, Path(temp_dir))

    def test_experiment_rows_and_retrieval_cache_persist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "eval.sqlite3"
            experiment_id = create_experiment("test", "hash", db_path)
            save_result({
                "experiment_id": experiment_id, "question_id": "q1", "strategy": "V2: Rule-based",
                "question": "test?", "category": "factual", "document_id": "paper-a",
                "expected_route": "TEXT_ONLY", "selected_route": "TEXT_ONLY", "actual_route": "TEXT_ONLY",
                "selected_model": "text-model", "confidence": 0.9, "routing_reason": "rule",
                "input_tokens": 12, "output_tokens": 5, "cost_usd": None, "latency_seconds": 0.2,
                "answer": "answer", "evaluation_reference": "ref", "evidence_refs": ["p1"],
                "retrieved_refs": [{"page": 1}], "error": None,
            }, db_path)
            self.assertEqual(get_result(experiment_id, "q1", "V2: Rule-based", db_path)["answer"], "answer")
            cache_put("key", "test?", [{"kind": "text", "document": "cached"}], db_path)
            self.assertEqual(cache_get("key", db_path)[0]["document"], "cached")


if __name__ == "__main__":
    unittest.main()
