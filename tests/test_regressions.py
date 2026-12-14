import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_hybrid import hybrid, llm, PROBLEM, IR
from answer import ReasonedAnswer
import run


class RegressionTests(unittest.TestCase):
    def test_limit_with_partial_hybrid_trace(self):
        with patch.object(llm, "_call", side_effect=[llm.LLMError("2048-token limit", '{"variables":'),
                                                     llm.LLMError("2048-token limit", '{"constraints":')]):
            with tempfile.TemporaryDirectory() as tmp:
                record = run.run_one({**PROBLEM, "id": "SYN"}, "hybrid", 1, Path(tmp))
                self.assertEqual(len(record["trace"]["attempts"]), 2)
                self.assertEqual(record["trace"]["attempts"][1]["raw"], '{"constraints":')
                self.assertIsNone(record["answer"])
                self.assertEqual(json.loads((Path(tmp)/"SYN__hybrid__run1.json").read_text()), record)

    def test_default_budget(self):
        self.assertEqual(llm.MAX_TOKENS, 2048)

    def test_malformed_json_recovery(self):
        with patch.object(llm, "_call", side_effect=['{"variables":', json.dumps(IR)]):
            result = hybrid.solve(PROBLEM)
        self.assertEqual(len(result["trace"]["attempts"]), 2)
        self.assertEqual(result["answer"]["solution"], {"Vase": 1})

    def test_objective_normalization(self):
        for status, expected in (("unique", None), ("optimal", 7)):
            r = ReasonedAnswer(reasoning="", status=status, solution={"x": 1}, objective=7)
            self.assertEqual(r.to_answer().objective, expected)
            self.assertEqual(r.to_answer().solution, {"x": 1})

    def test_direct_grid_projection(self):
        problem = {"answer_format": 'object whose keys are "1", "2" and whose values are objects with the keys "Color". Use exactly these values — Color: "green", "gold".'}
        trace = {}
        r = {"status": "unique", "solutions": [{"green": 2, "gold": 1}]}
        with patch.object(llm, "ask_json") as model:
            formatted = hybrid.present(problem, {}, r, trace)
        model.assert_not_called()
        self.assertEqual(formatted["solution"], {"1": {"Color":"gold"}, "2": {"Color":"green"}})
        self.assertEqual(trace["presentation"]["mode"], "direct")

    def test_equality_diagnostic(self):
        self.assertIn("use == for equality", hybrid.validate_ir({**IR, "constraints": ["Vase = 1"]})[0])
        expr = {**IR, "constraints": ["  Vase == 1  "]}
        self.assertEqual(hybrid.validate_ir(expr), [])
        self.assertEqual(hybrid.run_solver(expr)["status"], "unique")


if __name__ == "__main__":
    unittest.main()
