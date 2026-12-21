"""Finite-sample, weighted group selection audit with explicit abstentions.

AI-assisted original implementation; see README.md for assumptions and limits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import combinations, islice
from numbers import Integral, Real
from pathlib import Path
from typing import Iterable, TextIO


@dataclass(frozen=True)
class Observation:
    group: str
    prediction: int | None
    weight: float = 1.0


@dataclass(frozen=True)
class GroupSummary:
    group: str
    rows: int
    missing_rows: int
    total_weight: float
    observed_weight: float
    missing_weight: float
    positive_weight: float
    coverage: float
    observed_selection_rate: float | None
    missing_as_negative_rate: float
    selection_lower: float
    selection_upper: float


@dataclass(frozen=True)
class PairwiseGap:
    group_a: str
    group_b: str
    lower_a_minus_b: float
    upper_a_minus_b: float
    observed_a_minus_b: float | None
    missing_as_negative_a_minus_b: float


@dataclass(frozen=True)
class Disparity:
    # For max(rate) - min(rate), the lower bound relaxes each discrete
    # completion to any real rate in its interval. The upper is attainable.
    lower_continuous_relaxation: float
    upper_attainable: float
    observed_gap: float | None
    missing_as_negative_gap: float


@dataclass(frozen=True)
class AuditReport:
    groups: tuple[GroupSummary, ...]
    pairwise_gaps: tuple[PairwiseGap, ...]
    max_min_disparity: Disparity | None


def _sum(values: Iterable[float]) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("weights overflowed floating-point range") from exc
    if not math.isfinite(total):
        raise ValueError("weights overflowed floating-point range")
    return total


def _validate(row: Observation, index: int) -> float:
    if not isinstance(row, Observation):
        raise ValueError(f"row {index}: expected an Observation")
    if not isinstance(row.group, str) or not row.group.strip():
        raise ValueError(f"row {index}: group must be a nonempty string")
    p = row.prediction
    if p is not None and (not isinstance(p, Integral) or int(p) not in (0, 1)):
        raise ValueError(f"row {index}: prediction must be 0, 1 or None")
    if isinstance(row.weight, bool) or not isinstance(row.weight, Real):
        raise ValueError(f"row {index}: weight must be numeric, finite and nonnegative")
    try:
        weight = float(row.weight)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"row {index}: weight must be finite and nonnegative") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"row {index}: weight must be finite and nonnegative")
    return weight


def audit(rows: Iterable[Observation]) -> AuditReport:
    """Return group summaries, signed pairwise bounds and max-min bounds.

    Groups must be mutually exclusive and each must have positive total
    weight. Every missing prediction represents a binary outcome whose
    value is unknown. The intervals bound every completion of this finite
    dataset; they are not confidence intervals or legal fairness findings.
    """
    buckets: dict[str, dict[int | None, list[float]]] = {}
    for i, row in enumerate(rows, start=1):
        weight = _validate(row, i)
        bucket = buckets.setdefault(row.group, {0: [], 1: [], None: []})
        key = None if row.prediction is None else int(row.prediction)
        bucket[key].append(weight)
    if not buckets:
        raise ValueError("at least one observation is required")

    summaries = []
    for group, b in sorted(buckets.items()):
        positive, negative, missing = _sum(b[1]), _sum(b[0]), _sum(b[None])
        observed = _sum((positive, negative))
        total = _sum((positive, negative, missing))
        if total <= 0:
            raise ValueError(f"group {group!r} has no positive total weight")
        summaries.append(GroupSummary(
            group=group,
            rows=sum(map(len, b.values())),
            missing_rows=len(b[None]),
            total_weight=total,
            observed_weight=observed,
            missing_weight=missing,
            positive_weight=positive,
            coverage=observed / total,
            observed_selection_rate=positive / observed if observed > 0 else None,
            missing_as_negative_rate=positive / total,
            selection_lower=positive / total,
            selection_upper=_sum((positive, missing)) / total,
        ))

    pairs = []
    for a, b in combinations(summaries, 2):
        oa, ob = a.observed_selection_rate, b.observed_selection_rate
        pairs.append(PairwiseGap(
            group_a=a.group,
            group_b=b.group,
            lower_a_minus_b=a.selection_lower - b.selection_upper,
            upper_a_minus_b=a.selection_upper - b.selection_lower,
            observed_a_minus_b=oa - ob if oa is not None and ob is not None else None,
            missing_as_negative_a_minus_b=(
                a.missing_as_negative_rate - b.missing_as_negative_rate
            ),
        ))

    disparity = None
    if pairs:
        # Distinct-group maxima matter: a single wide interval must not
        # be used as both groups in the upper-bound computation.
        lower = max(0.0, max(g.selection_lower for g in summaries)
                    - min(g.selection_upper for g in summaries))
        upper = max(max(abs(p.lower_a_minus_b), abs(p.upper_a_minus_b)) for p in pairs)
        observed_rates = [g.observed_selection_rate for g in summaries]
        observed_gap = None
        if all(rate is not None for rate in observed_rates):
            observed_gap = max(observed_rates) - min(observed_rates)
        baseline = [g.missing_as_negative_rate for g in summaries]
        disparity = Disparity(lower, upper, observed_gap, max(baseline) - min(baseline))

    return AuditReport(tuple(summaries), tuple(pairs), disparity)


EXACT_MAX_WEIGHT = 100_000
EXACT_MAX_ROWS = 100_000
EXACT_MAX_GROUPS = 1000


@dataclass(frozen=True)
class ExactMinimum:
    gap: Fraction
    rates: tuple[tuple[str, Fraction], ...]
    attainable_rate_counts: tuple[tuple[str, int], ...]


def exact_minimum(rows: Iterable[Observation], *,
                  max_total_weight: int = EXACT_MAX_WEIGHT,
                  max_rows: int = EXACT_MAX_ROWS,
                  max_groups: int = EXACT_MAX_GROUPS) -> ExactMinimum | None:
    """Minimize max-minus-min group selection over binary completions.

    Accepts finite nonnegative integer-valued weights, with explicit resource
    limits. Returns an exact minimum and a witness of simultaneously attainable
    group rates, or None for a single group. This is finite-sample sensitivity,
    not statistical inference; the existing continuous bound remains useful
    for arbitrary noninteger weights.
    """
    for name, value in (("max_total_weight", max_total_weight),
                        ("max_rows", max_rows), ("max_groups", max_groups)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    totals = defaultdict(int)
    positives = defaultdict(int)
    missing = defaultdict(list)
    combined_weight = 0
    for index, row in enumerate(rows, 1):
        if index > max_rows:
            raise ValueError("row limit exceeded")
        if not isinstance(row, Observation):
            raise ValueError("expected Observation")
        group, pred, weight = row.group, row.prediction, row.weight
        if not isinstance(group, str) or not group.strip():
            raise ValueError("group must be a nonempty string")
        if pred is not None and (not isinstance(pred, Integral) or pred not in (0, 1)):
            raise ValueError("prediction must be 0, 1 or None")
        if (isinstance(weight, bool) or not isinstance(weight, Real)
                or not 0 <= weight <= max_total_weight or weight != int(weight)):
            raise ValueError("weight must be a nonnegative integer within the limit")
        weight = int(weight)
        combined_weight += weight
        if combined_weight > max_total_weight:
            raise ValueError("total weight limit exceeded")
        totals[group] += weight
        if len(totals) > max_groups:
            raise ValueError("group limit exceeded")
        if pred == 1:
            positives[group] += weight
        elif pred is None and weight:
            missing[group].append(weight)
    if not totals or any(w <= 0 for w in totals.values()):
        raise ValueError("each group must have positive total weight")
    if len(totals) == 1:
        return None

    names = sorted(totals)
    rate_lists = []
    for name in names:
        # Bit j is set iff some subset of missing positive weights sums to j.
        bits = 1
        for weight in missing[name]:
            bits |= bits << weight
        rates = []
        while bits:
            low = bits & -bits
            j = low.bit_length() - 1
            rates.append(Fraction(positives[name] + j, totals[name]))
            bits ^= low
        rate_lists.append(rates)

    # Smallest interval containing at least one point from every sorted list.
    # A heap advances the group currently at the minimum. All choices across
    # disjoint groups are independently attainable.
    heap = [(rates[0], i, 0) for i, rates in enumerate(rate_lists)]
    heapify(heap)
    current = [rates[0] for rates in rate_lists]
    high = max(current)
    best = high - heap[0][0]
    witness = tuple(current)
    while best:
        low, group_index, pos = heappop(heap)
        new_pos = pos + 1
        if new_pos == len(rate_lists[group_index]):
            break
        new_rate = rate_lists[group_index][new_pos]
        current[group_index] = new_rate
        high = max(high, new_rate)
        heappush(heap, (new_rate, group_index, new_pos))
        gap = high - heap[0][0]
        if gap < best:
            best, witness = gap, tuple(current)
    return ExactMinimum(best, tuple(zip(names, witness)),
                        tuple((n, len(r)) for n, r in zip(names, rate_lists)))


def read_csv(stream: TextIO, *, exact_integer_weights: bool = False) -> Iterable[Observation]:
    """Read strict group,prediction[,weight] input; blank predictions are missing.

    Additional columns, duplicate headers, malformed rows, ambiguous
    prediction values and blank explicit weights are rejected.
    """
    reader = csv.reader(stream, strict=True)
    header = next(reader, None)
    if header is None or len(header) != len(set(header)) or set(header) not in (
        {"group", "prediction"}, {"group", "prediction", "weight"}
    ):
        raise ValueError("CSV header must contain group,prediction and optionally weight")
    for fields in reader:
        line = reader.line_num
        if len(fields) != len(header):
            raise ValueError(f"CSV line {line}: wrong number of fields")
        row = dict(zip(header, fields))
        token = row["prediction"].strip()
        if token not in ("", "0", "1"):
            raise ValueError(f"CSV line {line}: prediction must be 0, 1 or blank")
        try:
            token_weight = row.get("weight", "1")
            if exact_integer_weights:
                decimal = Decimal(token_weight)
                if (not decimal.is_finite() or not 0 <= decimal <= EXACT_MAX_WEIGHT
                        or decimal != decimal.to_integral_value()):
                    raise ValueError("exact mode requires bounded nonnegative integer weights")
                weight = int(decimal)
            else:
                weight = float(token_weight)
        except (ValueError, InvalidOperation) as exc:
            message = ("exact mode requires bounded nonnegative integer weights"
                       if exact_integer_weights else "weight must be numeric")
            raise ValueError(f"CSV line {line}: {message}") from exc
        yield Observation(row["group"], int(token) if token else None, weight)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="CSV with group,prediction[,weight]")
    parser.add_argument("--exact-minimum", action="store_true",
                        help="also compute the attainable minimum disparity for bounded integer weights")
    args = parser.parse_args(argv)
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as f:
            if args.exact_minimum:
                rows = list(islice(read_csv(f, exact_integer_weights=True), EXACT_MAX_ROWS + 1))
                exact = exact_minimum(rows)
                output = asdict(audit(rows))
                output["exact_minimum"] = None if exact is None else {
                    "gap": str(exact.gap),
                    "rates": dict((name, str(rate)) for name, rate in exact.rates),
                    "attainable_rate_counts": dict(exact.attainable_rate_counts),
                }
            else:
                output = asdict(audit(read_csv(f)))
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
