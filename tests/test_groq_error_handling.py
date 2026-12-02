import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


class GroqErrorHandlingTests(unittest.TestCase):
    def test_api_failure_propagates_for_streamlit_to_report(self):
        sentence_transformers = ModuleType("sentence_transformers")
        sentence_transformers.SentenceTransformer = lambda *args, **kwargs: object()
        transformers = ModuleType("transformers")

        class Model:
            def to(self, *_):
                return self

            def eval(self):
                return self

        transformers.CLIPModel = SimpleNamespace(from_pretrained=lambda *_: Model())
        transformers.CLIPProcessor = SimpleNamespace(from_pretrained=lambda *_: object())
        with patch.dict(sys.modules, {
            "sentence_transformers": sentence_transformers,
            "transformers": transformers,
        }):
            sys.modules.pop("src.clients", None)
            clients = importlib.import_module("src.clients")

        failing_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=RuntimeError("rate limit"))
        )))
        with patch.object(clients, "get_groq_client", return_value=failing_client):
            with self.assertRaisesRegex(RuntimeError, "rate limit"):
                clients.generate_answer("Summarize this", "paper text")


if __name__ == "__main__":
    unittest.main()
