# MLOps SRE & Reliability Engineering: Event merging, TTD/TTM/TTR calculation, and Markdown postmortem export

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

class EventKind(Enum):
    FAULT_STARTED = "FAULT_STARTED"
    ALERT_FIRED = "ALERT_FIRED"
    SYMPTOM_INHIBITED = "SYMPTOM_INHIBITED"
    RUNBOOK_EXECUTED = "RUNBOOK_EXECUTED"
    HUMAN_ESCALATION = "HUMAN_ESCALATION"
    MITIGATED = "MITIGATED"
    RESOLVED = "RESOLVED"

@dataclass
class IncidentEvent:
    """Represents a single timestamped milestone emitted during a production incident."""
    timestamp: float
    kind: EventKind
    source: str
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def iso_utc(self) -> str:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

@dataclass
class ActionItem:
    """Follow-up engineering task derived from a blameless postmortem."""
    owner_team: str
    priority: str
    description: str
    target_date: str

class PostmortemReportGenerator:
    """
    Aggregates incident events from alerting, observability, and remediation systems
    to reconstruct timelines, compute TTD/TTM/TTR, and generate Markdown postmortems.
    """
    def __init__(
        self,
        incident_id: str,
        title: str,
        root_service: str,
        severity: str,
        slo_target: float = 0.999
    ):
        self.incident_id = incident_id
        self.title = title
        self.root_service = root_service
        self.severity = severity
        self.slo_target = slo_target

        self.events: List[IncidentEvent] = []
        self.action_items: List[ActionItem] = []
        self.root_cause_summary: str = ""
        self.went_well: List[str] = []
        self.went_wrong: List[str] = []

    def add_event(self, event: IncidentEvent):
        self.events.append(event)

    def add_action_item(self, owner_team: str, priority: str, description: str, target_date: str):
        self.action_items.append(ActionItem(owner_team, priority, description, target_date))

    def _first_ts(self, ordered_events: List[IncidentEvent], kind: EventKind) -> Optional[float]:
        for evt in ordered_events:
            if evt.kind == kind:
                return evt.timestamp
        return None

    def compute_metrics(self) -> Dict[str, Any]:
        """Computes TTD, TTM, TTR, and monthly 30-day error-budget consumption."""
        ordered = sorted(self.events, key=lambda e: e.timestamp)

        t_start = self._first_ts(ordered, EventKind.FAULT_STARTED)
        t_alert = self._first_ts(ordered, EventKind.ALERT_FIRED)
        t_mitigate = self._first_ts(ordered, EventKind.MITIGATED)
        t_resolve = self._first_ts(ordered, EventKind.RESOLVED)

        ttd_sec = round(t_alert - t_start, 1) if (t_start is not None and t_alert is not None) else None
        ttm_sec = round(t_mitigate - t_start, 1) if (t_start is not None and t_mitigate is not None) else None
        ttr_sec = round(t_resolve - t_start, 1) if (t_start is not None and t_resolve is not None) else None
        monthly_budget_sec = 30.0 * 86400.0 * (1.0 - self.slo_target)
        budget_consumed_pct = (
            round((ttr_sec / monthly_budget_sec) * 100.0, 2)
            if (ttr_sec is not None and monthly_budget_sec > 0)
            else None
        )

        suppressed_count = sum(1 for e in ordered if e.kind == EventKind.SYMPTOM_INHIBITED)

        return {
            "incident_id": self.incident_id,
            "root_service": self.root_service,
            "severity": self.severity,
            "time_to_detect_sec": ttd_sec,
            "time_to_mitigate_sec": ttm_sec,
            "time_to_resolve_sec": ttr_sec,
            "monthly_error_budget_sec": round(monthly_budget_sec, 1),
            "error_budget_consumed_pct": budget_consumed_pct,
            "suppressed_symptom_alerts": suppressed_count,
            "total_timeline_events": len(ordered)
        }

    def generate_markdown(self) -> str:
        """Renders a complete blameless postmortem document in Markdown."""
        ordered = sorted(self.events, key=lambda e: e.timestamp)
        metrics = self.compute_metrics()

        lines: List[str] = [
            f"# Blameless Postmortem: {self.incident_id} — {self.title}",
            "",
            f"* **Root Service:** `{self.root_service}`",
            f"* **Severity:** `{self.severity}`",
            f"* **SLO Target:** `{self.slo_target * 100:.3f}%`",
            "",
            "## Reliability Metrics",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Time to Detect (TTD) | `{metrics['time_to_detect_sec']}s` |",
            f"| Time to Mitigate (TTM) | `{metrics['time_to_mitigate_sec']}s` |",
            f"| Time to Resolve (TTR) | `{metrics['time_to_resolve_sec']}s` |",
            f"| Error Budget Consumed (30d) | `{metrics['error_budget_consumed_pct']}%` |",
            f"| Suppressed Symptom Alerts | `{metrics['suppressed_symptom_alerts']}` |",
            "",
            "## Root Cause Summary",
            self.root_cause_summary or "_Pending investigation._",
            "",
            "## Chronological Timeline (UTC)",
            "| Timestamp | Event Type | Source | Description |",
            "| --- | --- | --- | --- |",
        ]

        for evt in ordered:
            lines.append(f"| {evt.iso_utc()} | `{evt.kind.value}` | `{evt.source}` | {evt.description} |")

        lines.extend(["", "## What Went Well"])
        for item in self.went_well:
            lines.append(f"* {item}")

        lines.extend(["", "## Where We Got Lucky / Gaps Identified"])
        for item in self.went_wrong:
            lines.append(f"* {item}")

        lines.extend([
            "",
            "## Action Items",
            "| Priority | Owner | Target Date | Description |",
            "| --- | --- | --- | --- |",
        ])
        for action in self.action_items:
            lines.append(
                f"| `{action.priority}` | `{action.owner_team}` | {action.target_date} | {action.description} |"
            )

        return "\n".join(lines)

if __name__ == "__main__":
    print("--- MLOps SRE Milestone: Post-Incident Timeline & Postmortem Generator ---\n")

    t0 = 1766640000.0 
    pm = PostmortemReportGenerator(
        incident_id="INC-0001",
        title="Redis Feature Store Memory Saturation",
        root_service="redis_feature_store",
        severity="SEV-1",
        slo_target=0.999
    )

    pm.root_cause_summary = (
        "An unindexed batch backfill job wrote 1.4 GB of ephemeral keys without TTL expiration "
        "into the primary Redis feature store, triggering eviction stalls and downstream timeouts."
    )

    pm.add_event(IncidentEvent(t0 + 185, EventKind.MITIGATED, "runbook_executor", "PB-REDIS-OOM-01 evicted expired keys and shifted reads to replica."))
    pm.add_event(IncidentEvent(t0 + 0, EventKind.FAULT_STARTED, "telemetry_audit", "Batch backfill job began writing keys without TTL."))
    pm.add_event(IncidentEvent(t0 + 52, EventKind.SYMPTOM_INHIBITED, "alert_router", "Inhibited downstream latency alert on ml_api_gateway."))
    pm.add_event(IncidentEvent(t0 + 45, EventKind.ALERT_FIRED, "slo_monitor", "Fast-burn alert triggered on redis_feature_store (OOM)."))
    pm.add_event(IncidentEvent(t0 + 55, EventKind.SYMPTOM_INHIBITED, "alert_router", "Inhibited downstream timeout alert on recsys_ranker_api."))
    pm.add_event(IncidentEvent(t0 + 95, EventKind.RUNBOOK_EXECUTED, "runbook_executor", "Triggered automated playbook PB-REDIS-OOM-01."))
    pm.add_event(IncidentEvent(t0 + 420, EventKind.RESOLVED, "health_probe", "Primary memory stabilized at 41%; all inference SLOs healthy."))

    pm.went_well = [
        "Topology-based alert router suppressed 2 downstream symptom alerts, avoiding an alert storm.",
        "Automated runbook PB-REDIS-OOM-01 mitigated memory pressure within 90 seconds of execution."
    ]
    pm.went_wrong = [
        "Batch backfill pipeline bypassed mandatory TTL schema validation before writing to Redis."
    ]

    pm.add_action_item("data-infra-oncall", "P1", "Enforce mandatory TTL check in Redis ingestion client wrapper.", "2027-01-05")
    pm.add_action_item("ml-serving-oncall", "P2", "Add pre-OOM early warning threshold at 80% memory utilization.", "2027-01-12")

    print("Computed Incident Reliability Metrics:")
    print(json.dumps(pm.compute_metrics(), indent=2))

    print("\nGenerated Blameless Postmortem Markdown:\n")
    print(pm.generate_markdown())