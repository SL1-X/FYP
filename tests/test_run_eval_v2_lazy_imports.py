import importlib.util
import sys
import unittest
from pathlib import Path


class TestRunEvalV2LazyImports(unittest.TestCase):
    def test_importing_module_does_not_load_heavy_runtime_dependencies(self):
        module_path = Path(
            "/Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/run_eval_v2.py"
        )
        module_name = "run_eval_v2_lazy_test"

        for name in [
            module_name,
            "sentence_transformers",
            "app.services.chat_service",
            "app.services.retrieval_service",
        ]:
            sys.modules.pop(name, None)

        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        self.assertNotIn("sentence_transformers", sys.modules)
        self.assertNotIn("app.services.chat_service", sys.modules)
        self.assertNotIn("app.services.retrieval_service", sys.modules)


if __name__ == "__main__":
    unittest.main()
