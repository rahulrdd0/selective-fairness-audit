import itertools
import math
import random
import unittest
from fractions import Fraction

from selective_fairness_audit import Observation as Row, audit
from selective_fairness_audit import exact_minimum
from test_selective_fairness_audit import completion_rates

class TestExactDisparity(unittest.TestCase):
    def check_against_oracle(self, rows):
        rates = list(completion_rates(rows))
        expected = min(max(x.values()) - min(x.values()) for x in rates)
        actual = exact_minimum(rows)
        self.assertEqual(actual.gap, expected)
        witness = dict(actual.rates)
        self.assertIn(witness, rates)
        self.assertEqual(max(witness.values()) - min(witness.values()), expected)
        observed = audit(rows).max_min_disparity
        self.assertLessEqual(observed.lower_continuous_relaxation, float(expected) + 1e-12)
        self.assertLessEqual(float(expected), observed.upper_attainable + 1e-12)
        return len(rates)

    def test_exhaustive(self):
        labels = ("a","a","b","b","c","c")
        weights = (1,2,1,3,2,3)
        samples = assignments = 0
        for pattern in itertools.product((0,1,None), repeat=6):
            rows = [Row(g,p,w) for g,p,w in zip(labels,pattern,weights)]
            assignments += self.check_against_oracle(rows)
            samples += 1
        self.assertEqual((samples, assignments), (729,4096))

    def test_seeded(self):
        rng = random.Random(20261221)
        assignments = 0
        for _ in range(250):
            groups = rng.randrange(2,5)
            rows = [Row(str(g),rng.choice((0,1,None)),rng.randrange(1,6)) for g in range(groups)]
            rows.extend(Row(str(rng.randrange(groups)),rng.choice((0,1,None)),rng.randrange(6))
                        for _ in range(rng.randrange(7)))
            assignments += self.check_against_oracle(rows)
            self.assertEqual(exact_minimum(rows),exact_minimum(reversed(rows)))
        print("seeded datasets=250, enumerated completions=", assignments)

    def test_discrete_lower_bound(self):
        rows = [Row("a",None),Row("b",0),Row("b",1)]
        self.assertEqual(audit(rows).max_min_disparity.lower_continuous_relaxation, 0)
        self.assertEqual(exact_minimum(rows).gap, Fraction(1,2))

    def test_limits_and_invalid(self):
        for rows in ([],[Row("a",0,0)],[Row("a",0,.5)],[Row("a",1,math.inf)],
                     [Row("a",1,math.nan)],[Row("a",1,-1)],[Row("a",1,True)],
                     [Row("a",2)],[Row("",1)]):
            with self.subTest(rows=rows),self.assertRaises(ValueError): exact_minimum(rows)
        for limits in ({"max_total_weight":1},{"max_rows":1},{"max_groups":1},
                       {"max_rows":0}):
            with self.subTest(limits=limits),self.assertRaises(ValueError):
                exact_minimum([Row("a",None),Row("b",None)],**limits)

    def test_large_but_bounded(self):
        rows = [Row("a", None) for _ in range(5000)] + [Row("b",1,2500),Row("b",0,2500)]
        self.assertEqual(exact_minimum(rows).gap,0)
        self.assertIsNone(exact_minimum([Row("a",1)]))

if __name__ == "__main__": unittest.main()
