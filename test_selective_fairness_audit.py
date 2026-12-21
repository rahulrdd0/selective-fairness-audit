"""Regression checks and a separate exhaustive binary-completion oracle."""
import io
import itertools
import json
import math
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from selective_fairness_audit import Observation as Row, audit, read_csv


def completion_rates(rows):
    """Enumerate every binary completion using independent exact arithmetic."""
    missing = [i for i, row in enumerate(rows) if row.prediction is None]
    groups = sorted({row.group for row in rows})
    for bits in itertools.product((0, 1), repeat=len(missing)):
        replacements = dict(zip(missing, bits))
        rates = {}
        for group in groups:
            numerator = denominator = Fraction(0)
            for i, row in enumerate(rows):
                if row.group != group:
                    continue
                weight = Fraction(row.weight)
                value = replacements[i] if i in replacements else row.prediction
                denominator += weight
                numerator += weight * value
            rates[group] = numerator / denominator
        yield rates


class TestAudit(unittest.TestCase):
    def test_observed_and_missing_as_negative_diverge(self):
        report = audit([Row("a", 1), Row("a", 0),
                        Row("b", 1), Row("b", 0), Row("b", None), Row("b", None)])
        a, b = report.groups
        self.assertEqual(a.observed_selection_rate, b.observed_selection_rate)
        self.assertEqual(b.coverage, .5)
        self.assertEqual(b.missing_as_negative_rate, .25)
        self.assertEqual((b.selection_lower, b.selection_upper), (.25, .75))
        pair = report.pairwise_gaps[0]
        self.assertEqual((pair.lower_a_minus_b, pair.upper_a_minus_b), (-.25, .25))

    def test_all_missing_group_is_unknown_not_zero(self):
        report = audit([Row("a", None, 2), Row("b", 0)])
        a, _ = report.groups
        self.assertEqual(a.coverage, 0)
        self.assertIsNone(a.observed_selection_rate)
        self.assertEqual((a.selection_lower, a.selection_upper), (0, 1))
        self.assertIsNone(report.pairwise_gaps[0].observed_a_minus_b)
        self.assertIsNone(report.max_min_disparity.observed_gap)

    def test_weights_and_zero_weight_rows(self):
        a = audit([Row("a", 1, 2), Row("a", 0, 1),
                   Row("a", None, 3), Row("a", None, 0)]).groups[0]
        self.assertEqual(a.missing_rows, 2)
        self.assertEqual(a.total_weight, 6)
        self.assertEqual(a.coverage, .5)
        self.assertAlmostEqual(a.observed_selection_rate, 2/3)
        self.assertAlmostEqual(a.selection_lower, 1/3)
        self.assertAlmostEqual(a.selection_upper, 5/6)

    def test_complete_data_has_point_identification(self):
        report = audit([Row("a", 1), Row("a", 1), Row("b", 0), Row("b", 1)])
        gap = report.max_min_disparity
        self.assertEqual(gap.lower_continuous_relaxation, .5)
        self.assertEqual(gap.upper_attainable, .5)
        self.assertEqual(gap.observed_gap, .5)
        self.assertEqual(gap.missing_as_negative_gap, .5)

    def test_range_uses_distinct_groups(self):
        # A spans [0, 1], B is fixed at 0.5. The maximum attainable
        # between-group gap is 0.5, not A's own interval width of 1.
        report = audit([Row("a", None), Row("b", 0), Row("b", 1)])
        gap = report.max_min_disparity
        self.assertEqual(gap.upper_attainable, .5)
        self.assertEqual(gap.lower_continuous_relaxation, 0)
        # The relaxed lower need not itself be attainable for binary rows.
        rates = list(completion_rates([Row("a", None), Row("b", 0), Row("b", 1)]))
        self.assertEqual(min(max(r.values())-min(r.values()) for r in rates), Fraction(1, 2))

    def test_single_group_has_no_between_group_disparity(self):
        self.assertIsNone(audit([Row("a", 1)]).max_min_disparity)
        self.assertEqual(audit([Row("a", 1)]).pairwise_gaps, ())

    def test_input_order_and_weight_scaling(self):
        rows = [Row("b", None, .5), Row("a", 1, 3), Row("b", 1, 1), Row("a", 0, 1)]
        report = audit(rows)
        self.assertEqual(report, audit(reversed(rows)))
        scaled = audit(Row(r.group, r.prediction, 4*r.weight) for r in rows)
        self.assertEqual(report.pairwise_gaps, scaled.pairwise_gaps)
        self.assertEqual(report.max_min_disparity, scaled.max_min_disparity)

    def test_exhaustive_weighted_completion_oracle(self):
        # 3^6=729 partial prediction patterns; 4^6=4096 total completed
        # assignments across all patterns, for three disjoint groups.
        labels = ("a", "a", "b", "b", "c", "c")
        weights = (1, 2, .5, 1, 2, 3)
        pattern_count = assignment_count = 0
        for pattern in itertools.product((0, 1, None), repeat=6):
            rows = [Row(g, p, w) for g, p, w in zip(labels, pattern, weights)]
            report = audit(rows)
            reference = list(completion_rates(rows))
            pattern_count += 1
            assignment_count += len(reference)
            for g in report.groups:
                possible = [r[g.group] for r in reference]
                self.assertAlmostEqual(g.selection_lower, float(min(possible)))
                self.assertAlmostEqual(g.selection_upper, float(max(possible)))
            for p in report.pairwise_gaps:
                diffs = [r[p.group_a] - r[p.group_b] for r in reference]
                self.assertAlmostEqual(p.lower_a_minus_b, float(min(diffs)))
                self.assertAlmostEqual(p.upper_a_minus_b, float(max(diffs)))
            ranges = [max(r.values()) - min(r.values()) for r in reference]
            d = report.max_min_disparity
            self.assertLessEqual(d.lower_continuous_relaxation, float(min(ranges)) + 1e-12)
            self.assertAlmostEqual(d.upper_attainable, float(max(ranges)))
        self.assertEqual((pattern_count, assignment_count), (729, 4096))

    def test_invalid_inputs_fail_closed(self):
        for row in (Row("", 1), Row(" ", 1), Row("a", 2), Row("a", "1"),
                    Row("a", float("nan")), Row("a", 1, -1), Row("a", 1, math.inf),
                    Row("a", 1, math.nan), Row("a", 1, "1"), Row("a", 1, True)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit([row])
        with self.assertRaisesRegex(ValueError, "positive total weight"):
            audit([Row("a", 0, 0)])
        with self.assertRaisesRegex(ValueError, "at least one"):
            audit([])
        with self.assertRaisesRegex(ValueError, "overflow"):
            audit([Row("a", 1, 1e308), Row("a", 0, 1e308)])


class TestCSV(unittest.TestCase):
    def test_header_order_and_default_weight(self):
        rows = list(read_csv(io.StringIO("prediction,group\n1,a\n,b\n")))
        self.assertEqual(rows, [Row("a", 1), Row("b", None)])

    def test_reject_bad_headers_and_rows(self):
        for source in ("group,prediction,group\na,1,a\n",
                       "group,prediction,extra\na,1,x\n",
                       "group,prediction\na,NA\n",
                       "group,prediction\na\n",
                       "group,prediction\na,1,x\n",
                       "group,prediction,weight\na,1,\n"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                list(read_csv(io.StringIO(source)))

    def test_cli_reproduces_example_exactly(self):
        root = Path(__file__).parent
        run = subprocess.run([sys.executable, "-m", "selective_fairness_audit",
                              "example.csv"], cwd=root, check=True,
                             text=True, capture_output=True)
        self.assertEqual(run.stdout, (root / "example_report.json").read_text())
        self.assertEqual(json.loads(run.stdout)["max_min_disparity"]["upper_attainable"], .75)

    def test_cli_errors_without_traceback(self):
        root = Path(__file__).parent
        run = subprocess.run([sys.executable, "-m", "selective_fairness_audit",
                              "nonexistent_input.csv"], cwd=root,
                             text=True, capture_output=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn("error:", run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
