import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

class RuleSeverity(Enum):
    WARNING = "WARNING"
    BLOCKING = "BLOCKING"

class GateVerdict(Enum):
    PASS = "PASS_APPROVED"
    WARN = "PASS_WITH_WARNINGS"
    FAIL = "FAIL_QUARANTINED"

@dataclass
class ExpectationResult:
    """Audit outcome for a single data-quality assertion rule."""
    rule_name: str
    column: Optional[str]
    severity: RuleSeverity
    passed: bool
    observed_value: Any
    threshold: str
    failing_row_indices: List[int] = field(default_factory=list)
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "column": self.column or "__table__",
            "severity": self.severity.value,
            "passed": self.passed,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "failing_row_indices_sample": self.failing_row_indices[:5],
            "details": self.details
        }

class DataQualityGatekeeper:
    """
    Executes a Great-Expectations-style suite of tabular assertions against a batch
    of row dictionaries and emits a PASS / WARN / FAIL_QUARANTINED gate decision.
    """
    def __init__(self, suite_name: str):
        self.suite_name = suite_name
        self._rules: List[Callable[[List[Dict[str, Any]]], ExpectationResult]] = []

    def expect_row_count_between(
        self,
        min_rows: int,
        max_rows: int,
        severity: RuleSeverity = RuleSeverity.BLOCKING
    ):
        def _check(rows: List[Dict[str, Any]]) -> ExpectationResult:
            count = len(rows)
            passed = min_rows <= count <= max_rows
            return ExpectationResult(
                rule_name="expect_row_count_between",
                column=None,
                severity=severity,
                passed=passed,
                observed_value=count,
                threshold=f"[{min_rows}, {max_rows}]",
                details=f"Batch contains {count} rows."
            )
        self._rules.append(_check)

    def expect_column_non_null_ratio(
        self,
        column: str,
        min_non_null_ratio: float = 0.95,
        severity: RuleSeverity = RuleSeverity.BLOCKING
    ):
        def _check(rows: List[Dict[str, Any]]) -> ExpectationResult:
            if not rows:
                return ExpectationResult(
                    "expect_column_non_null_ratio", column, severity, False, 0.0,
                    f">= {min_non_null_ratio:.2%}", details="Empty batch."
                )
            null_indices = [i for i, r in enumerate(rows) if r.get(column) is None]
            non_null_ratio = (len(rows) - len(null_indices)) / len(rows)
            passed = non_null_ratio >= min_non_null_ratio
            return ExpectationResult(
                rule_name="expect_column_non_null_ratio",
                column=column,
                severity=severity,
                passed=passed,
                observed_value=round(non_null_ratio, 4),
                threshold=f">= {min_non_null_ratio}",
                failing_row_indices=null_indices,
                details=f"{len(null_indices)} null/missing values out of {len(rows)} rows."
            )
        self._rules.append(_check)

    def expect_column_values_between(
        self,
        column: str,
        min_value: float,
        max_value: float,
        severity: RuleSeverity = RuleSeverity.BLOCKING
    ):
        def _check(rows: List[Dict[str, Any]]) -> ExpectationResult:
            bad_indices: List[int] = []
            for i, r in enumerate(rows):
                val = r.get(column)
                if val is None:
                    continue
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not (min_value <= val <= max_value):
                    bad_indices.append(i)
            passed = len(bad_indices) == 0
            return ExpectationResult(
                rule_name="expect_column_values_between",
                column=column,
                severity=severity,
                passed=passed,
                observed_value=f"{len(bad_indices)} violations",
                threshold=f"[{min_value}, {max_value}]",
                failing_row_indices=bad_indices,
                details=f"Found {len(bad_indices)} out-of-range or non-numeric values."
            )
        self._rules.append(_check)

    def expect_column_values_in_set(
        self,
        column: str,
        allowed_values: Set[Any],
        severity: RuleSeverity = RuleSeverity.WARNING
    ):
        def _check(rows: List[Dict[str, Any]]) -> ExpectationResult:
            bad_indices = [
                i for i, r in enumerate(rows)
                if r.get(column) is not None and r.get(column) not in allowed_values
            ]
            passed = len(bad_indices) == 0
            return ExpectationResult(
                rule_name="expect_column_values_in_set",
                column=column,
                severity=severity,
                passed=passed,
                observed_value=f"{len(bad_indices)} unexpected values",
                threshold=f"in {sorted(str(v) for v in allowed_values)}",
                failing_row_indices=bad_indices,
                details=f"Found {len(bad_indices)} values outside approved categorical domain."
            )
        self._rules.append(_check)

    def expect_column_values_unique(
        self,
        column: str,
        severity: RuleSeverity = RuleSeverity.BLOCKING
    ):
        def _check(rows: List[Dict[str, Any]]) -> ExpectationResult:
            seen: Set[Any] = set()
            dup_indices: List[int] = []
            for i, r in enumerate(rows):
                val = r.get(column)
                if val is None:
                    continue
                if val in seen:
                    dup_indices.append(i)
                else:
                    seen.add(val)
            passed = len(dup_indices) == 0
            return ExpectationResult(
                rule_name="expect_column_values_unique",
                column=column,
                severity=severity,
                passed=passed,
                observed_value=f"{len(dup_indices)} duplicates",
                threshold="0 duplicates",
                failing_row_indices=dup_indices,
                details=f"Detected {len(dup_indices)} duplicate key entries."
            )
        self._rules.append(_check)

    def validate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Runs every registered expectation and computes the overall ingestion gate verdict."""
        results = [rule(rows) for rule in self._rules]
        blocking_failures = [r for r in results if not r.passed and r.severity == RuleSeverity.BLOCKING]
        warning_failures = [r for r in results if not r.passed and r.severity == RuleSeverity.WARNING]

        if blocking_failures:
            verdict = GateVerdict.FAIL
        elif warning_failures:
            verdict = GateVerdict.WARN
        else:
            verdict = GateVerdict.PASS

        return {
            "suite_name": self.suite_name,
            "row_count": len(rows),
            "gate_verdict": verdict.value,
            "total_rules": len(results),
            "passed_rules": sum(1 for r in results if r.passed),
            "blocking_failures": len(blocking_failures),
            "warning_failures": len(warning_failures),
            "results": [r.to_dict() for r in results]
        }

if __name__ == "__main__":
    print("--- MLOps Data Integrity: Expectation Suite & Ingestion Gatekeeper ---\n")

    gate = DataQualityGatekeeper("fraud_training_batch_v1")
    gate.expect_row_count_between(3, 10000, severity=RuleSeverity.BLOCKING)
    gate.expect_column_values_unique("tx_id", severity=RuleSeverity.BLOCKING)
    gate.expect_column_non_null_ratio("amount_usd", min_non_null_ratio=0.90, severity=RuleSeverity.BLOCKING)
    gate.expect_column_values_between("amount_usd", min_value=0.01, max_value=50000.0, severity=RuleSeverity.BLOCKING)
    gate.expect_column_values_in_set("currency", {"USD", "JPY", "INR"}, severity=RuleSeverity.WARNING)

    clean_batch = [
        {"tx_id": "tx_001", "amount_usd": 42.50, "currency": "USD"},
        {"tx_id": "tx_002", "amount_usd": 199.00, "currency": "JPY"},
        {"tx_id": "tx_003", "amount_usd": 18.75, "currency": "INR"},
    ]

    corrupted_batch = [
        {"tx_id": "tx_010", "amount_usd": 120.00, "currency": "USD"},
        {"tx_id": "tx_010", "amount_usd": -45.00, "currency": "XYZ"},
        {"tx_id": "tx_012", "amount_usd": None, "currency": "JPY"},
    ]

    print("Step 1: Validating clean ingestion batch:")
    clean_report = gate.validate(clean_batch)
    print(f"Verdict: {clean_report['gate_verdict']} ({clean_report['passed_rules']}/{clean_report['total_rules']} rules passed)\n")
    print("Step 2: Validating corrupted ingestion batch (expect FAIL_QUARANTINED):")
    bad_report = gate.validate(corrupted_batch)
    print(json.dumps(bad_report, indent=2))