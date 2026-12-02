import unittest

from routing.model_router import Route, route_query


def text_result(text="The method uses a randomized evaluation on three datasets."):
    return {"kind": "text", "document": text, "metadata": {"page": 2}}


def image_result(distance=0.2):
    return {
        "kind": "image", "document": "Page 3", "distance": distance,
        "metadata": {"page": 3, "image_path": "paper_page_3.jpg"},
    }


class ModelRouterTests(unittest.TestCase):
    def assert_route(self, expected, query, text=(), images=()):
        decision = route_query(query, text, images)
        self.assertEqual(decision.route, expected)
        self.assertGreaterEqual(decision.confidence, 0.0)
        self.assertLessEqual(decision.confidence, 1.0)
        return decision

    def test_abstract_summary_uses_text_model(self):
        self.assert_route(Route.TEXT_ONLY, "Summarize the abstract", [text_result()])

    def test_methodology_answerable_from_text_uses_text_model(self):
        self.assert_route(Route.TEXT_ONLY, "Explain the methodology", [text_result()])

    def test_explicit_figure_question_uses_vision(self):
        self.assert_route(Route.VISION_REQUIRED, "Explain Figure 3", [text_result()], [image_result()])

    def test_chart_interpretation_uses_vision(self):
        self.assert_route(Route.VISION_REQUIRED, "Interpret the chart on page 5", [text_result()], [image_result()])

    def test_architecture_diagram_uses_vision(self):
        self.assert_route(Route.VISION_REQUIRED, "What does the architecture diagram represent?", [text_result()])

    def test_comparison_of_visual_figures_uses_vision(self):
        self.assert_route(Route.VISION_REQUIRED, "Compare Figure 2 and Figure 4", [text_result()])

    def test_irrelevant_image_retrieval_does_not_force_vision(self):
        self.assert_route(Route.TEXT_ONLY, "Summarize the abstract", [text_result()], [image_result()])

    def test_empty_image_retrieval_uses_text(self):
        self.assert_route(Route.TEXT_ONLY, "What are the conclusions?", [text_result()], [])

    def test_ambiguous_without_text_uses_relevant_visual_fallback(self):
        decision = self.assert_route(Route.VISION_REQUIRED, "What explains this result?", [], [image_result(0.1)])
        self.assertTrue(decision.image_context_required)

    def test_irrelevant_image_without_text_does_not_claim_vision(self):
        self.assert_route(Route.TEXT_ONLY, "What explains this result?", [], [image_result(0.9)])

if __name__ == "__main__":
    unittest.main()
