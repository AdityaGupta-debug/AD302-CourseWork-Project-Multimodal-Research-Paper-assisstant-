import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.runner import run_experiment
from config import GROQ_TEXT_MODEL, GROQ_VISION_MODEL


class EvaluationRunnerTests(unittest.TestCase):
    def test_strategies_reuse_evidence_and_paid_calls_are_mocked(self):
        rows = []
        results = [
            {"id": "t1", "kind": "text", "document": "paper evidence", "distance": 0.1,
             "metadata": {"source": "paper.pdf", "page": 2}},
            {"id": "i1", "kind": "image", "document": "page 2", "distance": 0.1,
             "metadata": {"source": "paper.pdf", "page": 2, "image_path": "page2.jpg"}},
        ]
        vision = patch("evaluation.runner._generate_vision", return_value=SimpleNamespace(answer="visual", model="qwen", latency_seconds=.2, prompt_tokens=10, completion_tokens=3, estimated_cost_usd=None))
        text = patch("evaluation.runner._generate_text", return_value=SimpleNamespace(answer="text", model="gpt", latency_seconds=.1, prompt_tokens=8, completion_tokens=2, estimated_cost_usd=None))
        with patch("evaluation.runner.cached_retrieval", return_value=results) as retrieval, \
             patch("evaluation.runner.get_result", return_value=None), \
             patch("evaluation.runner.save_result", side_effect=rows.append), \
             patch("evaluation.runner._decision", side_effect=[
                 ("VISION_REQUIRED", GROQ_VISION_MODEL, 1.0, "baseline", 0),
                 ("TEXT_ONLY", GROQ_TEXT_MODEL, .9, "rules", 0),
                 ("VISION_REQUIRED", GROQ_VISION_MODEL, .8, "ml", 0),
             ]), vision as mock_vision, text as mock_text:
            run_experiment([{
                "question_id": "q1", "question": "Explain Figure 2", "category": "figure_diagram",
                "document_id": "paper.pdf", "expected_route": "VISION_REQUIRED",
                "evaluation_reference": "diagram", "evidence_refs": ["p2"],
            }], "exp1", model_path="missing-model.json")

        retrieval.assert_called_once()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["retrieved_refs"], rows[1]["retrieved_refs"])
        self.assertEqual(rows[0]["actual_route"], "VISION_REQUIRED")
        self.assertEqual(rows[1]["actual_route"], "TEXT_ONLY")
        self.assertEqual(rows[2]["actual_route"], "VISION_REQUIRED")
        self.assertEqual(mock_vision.call_count, 2)
        self.assertEqual(mock_text.call_count, 1)


if __name__ == "__main__":
    unittest.main()
