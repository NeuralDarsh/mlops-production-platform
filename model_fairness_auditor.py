# MLOps Governance & Responsible AI: Subgroup metrics, disparate impact ratio, and deployment bias gates

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

class FairnessVerdict(Enum):
    APPROVED = "APPROVED_FAIR"
    BLOCKED = "BLOCKED_BIAS_DETECTED"

@dataclass
class PredictionRecord:
    """Represents a single evaluation record with ground truth, prediction, and subgroup slice."""
    record_id: str
    group: str
    y_true: int  
    y_pred: int 

@dataclass
class SliceMetrics:
    """Confusion-matrix and fairness metrics computed for a single subgroup slice."""
    group: str
    count: int
    tp: int
    fp: int
    tn: int
    fn: int
    selection_rate: float
    tpr: float
    fpr: float
    accuracy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group,
            "count": self.count,
            "selection_rate": round(self.selection_rate, 4),
            "true_positive_rate": round(self.tpr, 4),
            "false_positive_rate": round(self.fpr, 4),
            "accuracy": round(self.accuracy, 4),
            "confusion_matrix": {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn}
        }

class ModelFairnessAuditor:
    """
    Audits binary classification predictions across demographic or regional slices
    using Demographic Parity, Disparate Impact (four-fifths rule), and Equalized Odds.
    """
    def __init__(
        self,
        min_disparate_impact_ratio: float = 0.80,
        max_dp_difference: float = 0.10,
        max_eo_tpr_gap: float = 0.10,
        max_eo_fpr_gap: float = 0.10,
        min_slice_size: int = 5
    ):
        self.min_disparate_impact_ratio = min_disparate_impact_ratio
        self.max_dp_difference = max_dp_difference
        self.max_eo_tpr_gap = max_eo_tpr_gap
        self.max_eo_fpr_gap = max_eo_fpr_gap
        self.min_slice_size = min_slice_size

    @staticmethod
    def _safe_div(num: int, den: int) -> float:
        return (num / den) if den > 0 else 0.0

    def _compute_slice_metrics(self, group: str, records: List[PredictionRecord]) -> SliceMetrics:
        tp = sum(1 for r in records if r.y_true == 1 and r.y_pred == 1)
        fp = sum(1 for r in records if r.y_true == 0 and r.y_pred == 1)
        tn = sum(1 for r in records if r.y_true == 0 and r.y_pred == 0)
        fn = sum(1 for r in records if r.y_true == 1 and r.y_pred == 0)

        n = len(records)
        selection_rate = self._safe_div(tp + fp, n)
        tpr = self._safe_div(tp, tp + fn)
        fpr = self._safe_div(fp, fp + tn)
        accuracy = self._safe_div(tp + tn, n)

        return SliceMetrics(
            group=group,
            count=n,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            selection_rate=selection_rate,
            tpr=tpr,
            fpr=fpr,
            accuracy=accuracy
        )

    def audit(
        self,
        model_name: str,
        records: List[PredictionRecord],
        reference_group: Optional[str] = None
    ) -> Dict[str, Any]:
        """Runs a full subgroup fairness audit and emits a release gate decision."""
        if not records:
            raise ValueError("Evaluation record list must not be empty.")

        grouped: Dict[str, List[PredictionRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.group, []).append(rec)

        slice_reports: List[SliceMetrics] = []
        skipped_small_slices: List[str] = []

        for group_name in sorted(grouped.keys()):
            items = grouped[group_name]
            if len(items) < self.min_slice_size:
                skipped_small_slices.append(group_name)
                continue
            slice_reports.append(self._compute_slice_metrics(group_name, items))

        if len(slice_reports) < 2:
            raise ValueError("At least two slices meeting min_slice_size are required for fairness comparison.")

        selection_rates = [s.selection_rate for s in slice_reports]
        tprs = [s.tpr for s in slice_reports]
        fprs = [s.fpr for s in slice_reports]

        if reference_group:
            ref_slice = next((s for s in slice_reports if s.group == reference_group), None)
            if ref_slice is None:
                raise KeyError(f"Reference group '{reference_group}' not found among eligible slices.")
            ref_rate = ref_slice.selection_rate
        else:
            ref_rate = max(selection_rates)

        disparate_impact_ratio = round(
            (min(selection_rates) / ref_rate) if ref_rate > 0 else 1.0,
            4
        )
        dp_diff = round(max(selection_rates) - min(selection_rates), 4)
        eo_tpr_gap = round(max(tprs) - min(tprs), 4)
        eo_fpr_gap = round(max(fprs) - min(fprs), 4)

        violations: List[str] = []
        if disparate_impact_ratio < self.min_disparate_impact_ratio:
            violations.append(
                f"Disparate impact ratio {disparate_impact_ratio:.4f} < {self.min_disparate_impact_ratio:.2f}"
            )
        if dp_diff > self.max_dp_difference:
            violations.append(
                f"Demographic parity difference {dp_diff:.4f} > {self.max_dp_difference:.2f}"
            )
        if eo_tpr_gap > self.max_eo_tpr_gap:
            violations.append(
                f"Equalized-odds TPR gap {eo_tpr_gap:.4f} > {self.max_eo_tpr_gap:.2f}"
            )
        if eo_fpr_gap > self.max_eo_fpr_gap:
            violations.append(
                f"Equalized-odds FPR gap {eo_fpr_gap:.4f} > {self.max_eo_fpr_gap:.2f}"
            )

        verdict = FairnessVerdict.APPROVED if not violations else FairnessVerdict.BLOCKED

        return {
            "model_name": model_name,
            "total_records": len(records),
            "fairness_verdict": verdict.value,
            "summary_metrics": {
                "disparate_impact_ratio": disparate_impact_ratio,
                "demographic_parity_difference": dp_diff,
                "equalized_odds_tpr_gap": eo_tpr_gap,
                "equalized_odds_fpr_gap": eo_fpr_gap,
            },
            "violations": violations,
            "skipped_small_slices": skipped_small_slices,
            "slices": [s.to_dict() for s in slice_reports]
        }

if __name__ == "__main__":
    print("--- MLOps Responsible AI: Model Fairness & Slice Auditor ---\n")

    auditor = ModelFairnessAuditor(
        min_disparate_impact_ratio=0.80,
        max_dp_difference=0.10,
        max_eo_tpr_gap=0.10,
        max_eo_fpr_gap=0.10,
        min_slice_size=5
    )

    fair_eval = [
        *[PredictionRecord(f"fa_{i}", "group_a", 1, 1) for i in range(4)],
        PredictionRecord("fa_4", "group_a", 1, 0),
        *[PredictionRecord(f"fa_{i}", "group_a", 0, 0) for i in range(5, 10)],
        *[PredictionRecord(f"fb_{i}", "group_b", 1, 1) for i in range(4)],
        PredictionRecord("fb_4", "group_b", 1, 0),
        *[PredictionRecord(f"fb_{i}", "group_b", 0, 0) for i in range(5, 10)],
    ]

    biased_eval = [
        *[PredictionRecord(f"ba_{i}", "group_a", 1, 1) for i in range(5)],
        PredictionRecord("ba_5", "group_a", 0, 1),
        *[PredictionRecord(f"ba_{i}", "group_a", 0, 0) for i in range(6, 10)],
        *[PredictionRecord(f"bb_{i}", "group_b", 1, 1) for i in range(2)],
        *[PredictionRecord(f"bb_{i}", "group_b", 1, 0) for i in range(2, 5)],
        *[PredictionRecord(f"bb_{i}", "group_b", 0, 0) for i in range(5, 10)],
    ]

    print("Step 1: Auditing Candidate A (balanced model):")
    fair_report = auditor.audit("credit_scorer_v2_balanced", fair_eval, reference_group="group_a")
    print(f"  Verdict: {fair_report['fairness_verdict']} | DIR={fair_report['summary_metrics']['disparate_impact_ratio']}\n")

    print("Step 2: Auditing Candidate B (biased model -> expect BLOCKED_BIAS_DETECTED):")
    biased_report = auditor.audit("credit_scorer_v3_candidate", biased_eval, reference_group="group_a")
    print(json.dumps(biased_report, indent=2))