# MLOps Governance & Release Documentation: Structured metadata, completeness gating, and JSON/Markdown export

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

class DossierStatus(Enum):
    APPROVED = "APPROVED_FOR_REGISTRY"
    BLOCKED = "BLOCKED_INCOMPLETE_DOSSIER"

@dataclass
class GovernanceGateResults:
    """Aggregated pass/fail verdicts from upstream MLOps governance checks."""
    lineage_verified: bool
    schema_compatible: bool
    data_quality_passed: bool
    pii_scrubbed: bool
    fairness_approved: bool

    def failing_gates(self) -> List[str]:
        failures: List[str] = []
        if not self.lineage_verified:
            failures.append("lineage_verified")
        if not self.schema_compatible:
            failures.append("schema_compatible")
        if not self.data_quality_passed:
            failures.append("data_quality_passed")
        if not self.pii_scrubbed:
            failures.append("pii_scrubbed")
        if not self.fairness_approved:
            failures.append("fairness_approved")
        return failures

@dataclass
class ModelCard:
    """Standardized Model Card capturing identity, usage bounds, metrics, and governance proof."""
    model_name: str
    version: str
    owner_team: str
    artifact_sha256: str
    model_type: str
    summary: str
    intended_uses: List[str] = field(default_factory=list)
    out_of_scope_uses: List[str] = field(default_factory=list)
    training_dataset_ref: str = ""
    evaluation_metrics: Dict[str, float] = field(default_factory=dict)
    fairness_metrics: Dict[str, float] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    gates: Optional[GovernanceGateResults] = None
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
class ModelCardGenerator:
    """
    Validates Model Card completeness and governance gate verdicts before rendering
    machine-readable JSON dossiers and human-readable Markdown Model Cards.
    """
    def validate(self, card: ModelCard) -> Dict[str, Any]:
        """Checks mandatory fields and upstream governance gate statuses."""
        missing_fields: List[str] = []

        if not card.model_name.strip():
            missing_fields.append("model_name")
        if not card.version.strip():
            missing_fields.append("version")
        if not card.owner_team.strip():
            missing_fields.append("owner_team")
        if len(card.artifact_sha256.strip()) < 16:
            missing_fields.append("artifact_sha256 (min 16 hex chars)")
        if not card.training_dataset_ref.strip():
            missing_fields.append("training_dataset_ref")
        if not card.intended_uses:
            missing_fields.append("intended_uses")
        if not card.out_of_scope_uses:
            missing_fields.append("out_of_scope_uses")
        if not card.evaluation_metrics:
            missing_fields.append("evaluation_metrics")
        if not card.limitations:
            missing_fields.append("limitations")

        failed_gates = card.gates.failing_gates() if card.gates else ["gates_missing"]
        is_ready = (len(missing_fields) == 0) and (len(failed_gates) == 0)

        return {
            "model": f"{card.model_name}@{card.version}",
            "status": DossierStatus.APPROVED.value if is_ready else DossierStatus.BLOCKED.value,
            "missing_required_fields": missing_fields,
            "failed_governance_gates": failed_gates,
            "ready_for_promotion": is_ready
        }

    def export_json(self, card: ModelCard) -> str:
        """Exports the Model Card paired with its validation audit as formatted JSON."""
        validation = self.validate(card)
        payload = {
            "validation": validation,
            "model_card": asdict(card)
        }
        return json.dumps(payload, indent=2)

    def export_markdown(self, card: ModelCard) -> str:
        """Renders a clean, registry-ready Markdown Model Card."""
        validation = self.validate(card)

        lines: List[str] = [
            f"# Model Card: {card.model_name} (`{card.version}`)",
            "",
            f"* **Release Status:** `{validation['status']}`",
            f"* **Owner Team:** `{card.owner_team}`",
            f"* **Model Type:** {card.model_type}",
            f"* **Artifact SHA-256:** `{card.artifact_sha256[:16]}...`",
            f"* **Training Dataset:** `{card.training_dataset_ref}`",
            f"* **Generated At:** {card.generated_at_utc}",
            "",
            "## Summary",
            card.summary,
            "",
            "## Intended Use",
        ]
        for item in card.intended_uses:
            lines.append(f"* {item}")

        lines.extend(["", "## Out-of-Scope Uses"])
        for item in card.out_of_scope_uses:
            lines.append(f"* {item}")

        lines.extend([
            "",
            "## Evaluation Metrics",
            "| Metric | Value |",
            "| --- | --- |",
        ])
        for k, v in card.evaluation_metrics.items():
            lines.append(f"| `{k}` | `{v}` |")

        if card.fairness_metrics:
            lines.extend([
                "",
                "## Fairness & Slice Audit Metrics",
                "| Fairness Metric | Value |",
                "| --- | --- |",
            ])
            for k, v in card.fairness_metrics.items():
                lines.append(f"| `{k}` | `{v}` |")

        lines.extend(["", "## Limitations & Operational Risks"])
        for item in card.limitations:
            lines.append(f"* {item}")

        lines.extend([
            "",
            "## Upstream Governance Gate Verdicts",
            "| Gate | Passed |",
            "| --- | --- |",
        ])
        if card.gates:
            for gate_name, passed in asdict(card.gates).items():
                badge = "PASS" if passed else "FAIL"
                lines.append(f"| `{gate_name}` | `{badge}` |")
        else:
            lines.append("| `gates_missing` | `FAIL` |")

        return "\n".join(lines)

if __name__ == "__main__":
    print("--- MLOps Governance: Model Card & Compliance Dossier Generator ---\n")

    generator = ModelCardGenerator()

    approved_card = ModelCard(
        model_name="fraud_risk_xgb",
        version="v2.1.0",
        owner_team="ml-risk-platform",
        artifact_sha256="a3f8c9e12b4d567890abcdef1234567890abcdef12345678",
        model_type="Gradient Boosted Decision Trees (ONNX)",
        summary="Scores real-time card transactions for anomalous fraud probability with sub-20ms serving latency.",
        intended_uses=[
            "Real-time transaction risk scoring to prioritize manual review queues.",
            "Shadow evaluation and alerting across AP-Northeast and South Asia regions."
        ],
        out_of_scope_uses=[
            "Fully automated account termination without human analyst review.",
            "Credit underwriting or loan eligibility decisions."
        ],
        training_dataset_ref="ds_txn_q4@v4.0 (point-in-time verified)",
        evaluation_metrics={"roc_auc": 0.964, "pr_auc": 0.842, "p99_latency_ms": 18.4},
        fairness_metrics={
            "disparate_impact_ratio": 0.94,
            "demographic_parity_difference": 0.03,
            "equalized_odds_tpr_gap": 0.04
        },
        limitations=[
            "Performance may degrade for newly onboarded merchant categories with sparse history.",
            "Requires fresh 1-hour velocity features from Redis feature store (max TTL 30m)."
        ],
        gates=GovernanceGateResults(
            lineage_verified=True,
            schema_compatible=True,
            data_quality_passed=True,
            pii_scrubbed=True,
            fairness_approved=True
        )
    )
    blocked_card = ModelCard(
        model_name="credit_scorer_v3",
        version="v3.0.0-rc1",
        owner_team="ml-lending",
        artifact_sha256="deadbeef12345678",
        model_type="Logistic Regression",
        summary="Candidate credit risk model.",
        intended_uses=["Pre-screening loan applications."],
        out_of_scope_uses=[],
        training_dataset_ref="ds_loans_2026@v1",
        evaluation_metrics={"roc_auc": 0.891},
        limitations=["Sensitive to sparse income histories."],
        gates=GovernanceGateResults(
            lineage_verified=True,
            schema_compatible=True,
            data_quality_passed=True,
            pii_scrubbed=True,
            fairness_approved=False
        )
    )

    print("Step 1: Validating incomplete candidate card (expect BLOCKED_INCOMPLETE_DOSSIER):")
    print(json.dumps(generator.validate(blocked_card), indent=2))

    print("\nStep 2: Generating Markdown Model Card for approved release:\n")
    print(generator.export_markdown(approved_card))