import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hybrid
import llm


PROBLEM = {
    "text": "A vase has one place on a shelf.",
    "answer_format": 'Put into "solution" an object that maps each of "Vase" to its position (integer).',
}
IR = {"variables": {"Vase": [1, 1]}}


class HybridTests(unittest.TestCase):
    def test_valid(self):
        ir = {"variables": {"x": {"values": [2, 4]}, "y": [-1, 5]},
              "constraints": ["(x < y) + (y == 0) <= 1", "abs(y) <= 3"], "all_different": [["x", "y"]]}
        self.assertEqual(hybrid.validate_ir(ir), [])

    def test_names(self):
        errors = hybrid.validate_ir({**IR, "constraints": ["bad == 3"], "all_different": [["Vase", "other"]]})
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("unknown variable" in error for error in errors))

    def test_domains(self):
        for domain in ([9, 1], {"values": []}, [False, 1], {"values": [1.0]}, [1, 2, 3]):
            with self.subTest(domain=domain):
                self.assertTrue(hybrid.validate_ir({"variables": {"x": domain}}))

    def test_operators(self):
        for expr in ("Vase ** 2 == 1", "Vase / 2 == 0", "abs(Vase, a=2) == 1", "Vase === 1"):
            with self.subTest(expr=expr):
                self.assertTrue(hybrid.validate_ir({**IR, "constraints": [expr]}))

    def test_bad_objective(self):
        self.assertTrue(hybrid.validate_ir({**IR, "objective": {"maximize": "Vase", "minimize": "Vase"}}))

    def test_invalid_json_retry(self):
        with patch.object(llm, "ask_json", side_effect=[llm.LLMError("bad JSON", "{"), (IR, "{}")]) as mock:
            output = hybrid.solve(PROBLEM)
        self.assertEqual(mock.call_count, 2)
        self.assertIn("bad JSON", mock.call_args.args[0])
        self.assertEqual(output["trace"]["attempts"][0]["raw"], "{")
        self.assertEqual(output["answer"], {"status": "unique", "solution": {"Vase": 1}, "objective": None})

    def test_invalid_ir_retry_is_bounded(self):
        invalid = ({**IR, "constraints": ["bad == 3"]}, "bad")
        with patch.object(llm, "ask_json", return_value=invalid) as mock:
            with self.assertRaises(hybrid.HybridError) as ctx:
                hybrid.solve(PROBLEM)
        self.assertEqual(mock.call_count, 2)
        self.assertIn("unknown variable", mock.call_args.args[0])
        self.assertEqual(len(ctx.exception.trace["attempts"]), 2)

    def test_none(self):
        self.assertEqual(hybrid.run_solver({**IR, "constraints": ["Vase == 9"]})["status"], "none")

    def test_unique(self):
        self.assertEqual(hybrid.run_solver(IR)["status"], "unique")

    def test_multiple(self):
        result = hybrid.run_solver({"variables": {"Vase": [1, 3]}})
        self.assertEqual(result["status"], "multiple")
        self.assertEqual(len(result["solutions"]), 2)
        self.assertNotEqual(*result["solutions"])

    def test_optimal(self):
        for sense, value in (("maximize", 3), ("minimize", 1)):
            with self.subTest(sense=sense):
                result = hybrid.run_solver({"variables": {"x": [1, 3]}, "objective": {sense: "x"}})
                self.assertEqual(result["status"], "optimal")
                self.assertEqual(result["objective"], value)

    def test_bad_answer(self):
        with patch.object(llm, "ask_json", side_effect=[
            ({"variables": {"x": [1, 1]}}, "{}"), ({"solution": {"wrong": 1}}, '{"wrong":1}')
        ]):
            with self.assertRaisesRegex(hybrid.HybridError, "solution keys") as ctx:
                hybrid.solve(PROBLEM)
        self.assertIn("solver", ctx.exception.trace)
        self.assertIn("presentation", ctx.exception.trace)


if __name__ == "__main__":
    unittest.main()
