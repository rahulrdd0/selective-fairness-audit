# Selective prediction fairness audit

A dependency-free Python tool for reporting group prediction coverage, observed selection rates, and finite-sample sensitivity bounds when binary predictions are missing or withheld. It is a diagnostic, not a fairness classifier or a decision-making system.

When a model abstains, treating every missing prediction as negative can change the apparent group disparity. Ignoring the missing predictions also changes the denominator and may conceal unequal coverage. This tool presents the different quantities side by side instead of treating either convention as ground truth.

## Run the audit

Requires Python 3.10 or newer; no third-party dependencies. Download or clone the repository and run:

```bash
python -m selective_fairness_audit example.csv
python -m unittest -v
```

Alternatively, install from a local clone (Python 3.10+):

```bash
python -m pip install .
selective-fairness-audit example.csv
selective-fairness-audit example.csv --exact-minimum
```

The same Python API and `python -m selective_fairness_audit` command remain available. Installing locally requires a setuptools build environment; the installed audit itself has no third-party runtime dependencies. This distribution is not represented as published on PyPI.

To audit your own CSV, use the same command with your input filename. The file must have the headers `group,prediction` and optionally `weight`. Each prediction must be `0`, `1`, or blank (unknown). Weights default to 1, must be finite and nonnegative, and each group must have positive total weight. Other columns and ambiguous prediction strings are rejected. Group labels are nonempty strings, and exact label values are retained.

Example input:

```csv
group,prediction,weight
A,1,1
A,0,1
B,1,1
B,0,1
B,,1
B,,1
```

```python
from selective_fairness_audit import Observation, audit

report = audit([
    Observation("A", 1), Observation("A", 0),
    Observation("B", 1), Observation("B", 0),
    Observation("B", None), Observation("B", None),
])
for g in report.groups:
    print(g.group, g.coverage, g.observed_selection_rate,
          g.selection_lower, g.selection_upper)
print(report.pairwise_gaps[0])
```

Both groups have observed selection rate 0.5, but coverage is 1.0 for A and 0.5 for B. Counting missing predictions as negative gives B a rate of 0.25. If all missing predictions could have been either binary value, B's compatible full-data selection rate is bounded by [0.25, 0.75], and the signed gap A minus B is bounded by [-0.25, 0.25]. The signs and endpoints matter; neither a point estimate from the observed subset nor a missing-as-negative calculation settles the full-data disparity.

The included [three-group example](example.csv) produces [this JSON report](example_report.json). All example records are synthetic.

## Optional exact finite-completion minimum

For integer-weight records, request the exact attainable minimum across all
binary completions:

```bash
python -m selective_fairness_audit example.csv --exact-minimum
```

The existing report fields are unchanged; exact mode appends one
`exact_minimum` object containing an exact rational gap, one simultaneously
attainable rate per group (strings such as `"1/2"`), and the count of
attainable rates in each group. A single group produces null. The result is
a finite-data sensitivity calculation, not a confidence interval or a
legal fairness finding. It returns a witness of rates, not individual
missing-label assignments.

Example: if A has one unknown binary prediction and B has one positive
and one negative, the continuous lower bound is 0 but the exact gap is 1/2.
For exact mode, CSV weights must be nonnegative integers (integer-valued
decimal notation is accepted); input limits are 100,000 rows, 100,000
combined weight, and 1,000 groups. Noninteger or excessive inputs fail
with an explanatory error. The default audit still supports ordinary
finite fractional weights.

The optional mode computes reachable positive-weight sums using a
bitset per group and finds the smallest range covering one attainable
rate from each group using a heap and exact fractions. Its memory and time
depend on weight totals as well as row counts. See
[example exact report](example_exact_report.json).

## Interpretation and assumptions

For each group, let W be total weight, O observed-prediction weight, P observed positive weight, and M missing-prediction weight. Thus W = O + M.

- **Coverage:** O / W.
- **Observed selection:** P / O, reported as null if O = 0.
- **Missing-as-negative sensitivity scenario:** P / W.
- **Compatible full-data selection endpoints:** L = P / W and U = (P + M) / W. The endpoints are attainable by filling all missing predictions with 0 or with 1, respectively.
- **Pairwise signed gap A minus B:** [L_A - U_B, U_A - L_B]. Endpoints are attainable for disjoint groups.
- **Across-group max-minus-min disparity:** a valid lower bound is max(0, max(L) - min(U)); an attainable upper bound is max(U_i - L_j) over *distinct* groups i and j. The lower bound relaxes discrete binary completions to continuous intervals; it need not be attained by any finite completion.

For the last point, suppose A has one missing prediction and B has one positive and one negative. A's possible rates are 0 and 1, while B's rate is fixed at 0.5. The actual max-minus-min gap is always 0.5, even though the continuous-relaxation lower bound is 0. The tool explicitly distinguishes those concepts.

The endpoint calculations do not assume missingness at random. They are finite-data identification bounds, **not confidence intervals**. With weighted or finite binary records, not all intermediate values are necessarily attainable. We use floating-point arithmetic, so results are subject to numerical rounding. If missing predictions are by design actual non-selections, the missing-as-negative convention might be appropriate for that particular outcome; the bounds answer a different question about unknown binary completions.

The records must represent mutually exclusive groups within one analysis, with nonnegative weights. The tool does not infer group membership, model outcomes, causation, or any fairness or legal threshold. It does not provide population inference, uncertainty intervals, equalized-odds analysis, or an analysis of actual deployment outcomes. Pairwise output grows quadratically with the number of groups. Input rows are held in group buckets; this is intended for ordinary audit-scale data, not a streaming or distributed implementation.

The script operates locally and makes no network requests. Only use data you are permitted to analyze. Avoid sharing individual records, sensitive group labels, or small group counts without suitable protections.

## Validation

`python -m unittest -v` checks weighted rates, zero-weight rows, fully missing groups, no-missing groups, malformed CSV, signed gaps, CLI output, and edge cases of the multi-group disparity bounds.

A separate test oracle uses exact rational arithmetic and enumerates every possible binary completion for 729 distinct partially observed six-row patterns across three groups with nonuniform weights. In total it checks 4,096 completed assignments across those patterns, verifying attainable group and pairwise endpoints, attainment of the across-group maximum, and validity (not necessarily attainment) of the relaxed minimum.

Recorded run: Python 3.12.16; 13 tests passed. The example report is also tested against the CLI output.

## Related discussion and reuse

The motivation builds on a [public Fairlearn discussion of missing predictions](https://github.com/fairlearn/fairlearn/issues/1863#issuecomment-7898694589). This is a separate, original standalone tool, not a Fairlearn patch, endorsement, or an accepted upstream contribution. No Fairlearn source code or third-party datasets are included.

The code is licensed under [BSD 3-Clause](LICENSE). Independent reproduction and constructive feedback are welcome: please open an issue with the version or commit, Python version, synthetic input and expected versus observed output. Do not include confidential or personal data.

**AI assistance:** OpenAI Codex assisted with designing, implementing, testing and documenting this tool. The tests are local reproduction results, not independent third-party validation.
