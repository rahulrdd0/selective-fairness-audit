import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent


def run(source, exact=True):
    with tempfile.TemporaryDirectory() as directory:
        csv = Path(directory) / "input.csv"
        csv.write_text(source, encoding="utf-8")
        args = [sys.executable, "-m", "selective_fairness_audit", str(csv)]
        if exact:
            args.append("--exact-minimum")
        return subprocess.run(args, cwd=ROOT, text=True, capture_output=True)


class TestExactCLI(unittest.TestCase):
    def test_discrete_result_and_unchanged_fields(self):
        src = "group,prediction,weight\na,,1\nb,0,1\nb,1,1\n"
        base, exact = run(src, False), run(src)
        self.assertEqual((base.returncode, exact.returncode), (0, 0))
        report = json.loads(exact.stdout)
        extra = report.pop("exact_minimum")
        self.assertEqual(report, json.loads(base.stdout))
        self.assertEqual(extra["gap"], "1/2")
        self.assertEqual(extra["attainable_rate_counts"], {"a":2,"b":1})
        self.assertEqual(extra["rates"]["b"], "1/2")

    def test_one_group(self):
        result = run("group,prediction\na,\n")
        self.assertEqual(result.returncode, 0)
        self.assertIsNone(json.loads(result.stdout)["exact_minimum"])

    def test_fractional_weights_rejected_without_rounding(self):
        for value in ("0.5", "1.00000000000000001", "NaN", "Infinity", "-1",
                      "1e100000", ""):
            with self.subTest(value=value):
                result = run(f"group,prediction,weight\na,1,{value}\nb,0,1\n")
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)
                self.assertIn("integer weights", result.stderr)

    def test_decimal_integer_notation(self):
        result = run("group,prediction,weight\na,,2.00\nb,1,1e0\nb,0,1.0\n")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["exact_minimum"]["gap"],"1/2")

    def test_total_weight_limit(self):
        result = run("group,prediction,weight\na,,100000\nb,1,1\n")
        self.assertEqual(result.returncode, 2)
        self.assertIn("total weight limit exceeded", result.stderr)
        self.assertEqual(result.stdout, "")

if __name__ == "__main__":
    unittest.main()
