# MLOps SRE & Incident Automation: Dependency topology graphs, causal inhibition rules, and incident routing

import json
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

class AlertSeverity(Enum):
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

@dataclass
class AlertEvent:
    """Represents a single incoming alert emitted by metrics, logs, or SLO monitors."""
    alert_id: str
    service: str
    summary: str
    severity: AlertSeverity
    timestamp: float = field(default_factory=time.time)
    source: str = "prometheus_slo"

@dataclass
class CorrelatedIncident:
    """Groups one root-cause alert alongside its inhibited downstream symptom alerts."""
    incident_id: str
    root_alert: AlertEvent
    assigned_team: str
    symptom_alerts: List[AlertEvent] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "assigned_team": self.assigned_team,
            "root_service": self.root_alert.service,
            "root_severity": self.root_alert.severity.value,
            "root_summary": self.root_alert.summary,
            "suppressed_symptom_count": len(self.symptom_alerts),
            "correlated_symptoms": [
                {
                    "alert_id": s.alert_id,
                    "service": s.service,
                    "severity": s.severity.value,
                    "summary": s.summary
                }
                for s in self.symptom_alerts
            ]
        }

class AlertCorrelationRouter:
    """
    Suppresses downstream alert storms by correlating incoming alerts against a
    service dependency topology graph and grouping symptoms under root-cause incidents.
    """
    def __init__(self):
        self._upstream_deps: Dict[str, Set[str]] = {}
        self._service_owners: Dict[str, str] = {}
        self._active_incidents_by_service: Dict[str, CorrelatedIncident] = {}
        self._incident_seq = 0
        self.total_alerts_received = 0
        self.total_pages_triggered = 0
        self.total_alerts_inhibited = 0

    def register_service(self, service: str, owner_team: str, depends_on: Optional[List[str]] = None):
        """Registers a microservice node, its owning on-call team, and upstream dependencies."""
        self._service_owners[service] = owner_team
        self._upstream_deps.setdefault(service, set())
        if depends_on:
            for upstream in depends_on:
                self._upstream_deps[service].add(upstream)
                self._upstream_deps.setdefault(upstream, set())

    def _find_active_upstream_root(self, service: str) -> Optional[CorrelatedIncident]:
        """Performs BFS upward through dependencies to find an active CRITICAL root incident."""
        visited: Set[str] = {service}
        queue = deque(self._upstream_deps.get(service, set()))

        while queue:
            upstream_svc = queue.popleft()
            if upstream_svc in visited:
                continue
            visited.add(upstream_svc)

            incident = self._active_incidents_by_service.get(upstream_svc)
            if incident and incident.root_alert.severity == AlertSeverity.CRITICAL:
                return incident

            for parent in self._upstream_deps.get(upstream_svc, set()):
                if parent not in visited:
                    queue.append(parent)

        return None

    def _find_active_downstream_incidents(self, root_service: str) -> List[CorrelatedIncident]:
        """
        Finds already-opened downstream incidents that should be retroactively absorbed
        if the true upstream root-cause alert arrives slightly later.
        """
        absorbed: List[CorrelatedIncident] = []
        for svc, inc in list(self._active_incidents_by_service.items()):
            if svc == root_service:
                continue
            if self._is_upstream_of(root_service, svc):
                absorbed.append(inc)
        return absorbed

    def _is_upstream_of(self, candidate_root: str, target_service: str) -> bool:
        visited: Set[str] = set()
        queue = deque(self._upstream_deps.get(target_service, set()))
        while queue:
            curr = queue.popleft()
            if curr == candidate_root:
                return True
            if curr not in visited:
                visited.add(curr)
                queue.extend(self._upstream_deps.get(curr, set()))
        return False

    def ingest_alert(self, alert: AlertEvent) -> Dict[str, Any]:
        """Evaluates an incoming alert for deduplication, upstream inhibition, or paging."""
        self.total_alerts_received += 1

        if alert.service in self._active_incidents_by_service:
            existing = self._active_incidents_by_service[alert.service]
            existing.symptom_alerts.append(alert)
            self.total_alerts_inhibited += 1
            return {
                "action": "SUPPRESS_DUPLICATE_SERVICE",
                "alert_id": alert.alert_id,
                "incident_id": existing.incident_id
            }
        upstream_incident = self._find_active_upstream_root(alert.service)
        if upstream_incident is not None:
            upstream_incident.symptom_alerts.append(alert)
            self.total_alerts_inhibited += 1
            return {
                "action": "INHIBIT_DOWNSTREAM_SYMPTOM",
                "alert_id": alert.alert_id,
                "service": alert.service,
                "linked_root_incident": upstream_incident.incident_id,
                "root_cause_service": upstream_incident.root_alert.service
            }

        self._incident_seq += 1
        inc_id = f"INC-{self._incident_seq:04d}"
        owner = self._service_owners.get(alert.service, "platform-sre-default")
        new_incident = CorrelatedIncident(
            incident_id=inc_id,
            root_alert=alert,
            assigned_team=owner
        )
        if alert.severity == AlertSeverity.CRITICAL:
            to_absorb = self._find_active_downstream_incidents(alert.service)
            for child_inc in to_absorb:
                new_incident.symptom_alerts.append(child_inc.root_alert)
                new_incident.symptom_alerts.extend(child_inc.symptom_alerts)
                del self._active_incidents_by_service[child_inc.root_alert.service]
                self.total_alerts_inhibited += 1

        self._active_incidents_by_service[alert.service] = new_incident
        self.total_pages_triggered += 1

        return {
            "action": "PAGE_ROOT_INCIDENT",
            "alert_id": alert.alert_id,
            "incident_id": inc_id,
            "service": alert.service,
            "assigned_team": owner
        }

    def get_summary_report(self) -> Dict[str, Any]:
        noise_reduction_pct = (
            round((self.total_alerts_inhibited / self.total_alerts_received) * 100.0, 2)
            if self.total_alerts_received > 0 else 0.0
        )
        return {
            "total_alerts_received": self.total_alerts_received,
            "pages_triggered": self.total_pages_triggered,
            "alerts_inhibited_or_grouped": self.total_alerts_inhibited,
            "alert_noise_reduction_pct": noise_reduction_pct,
            "active_incidents": [
                inc.to_dict() for inc in self._active_incidents_by_service.values()
            ]
        }
if __name__ == "__main__":
    print("--- MLOps Incident Automation: Alert Correlation & Root-Cause Router ---\n")

    router = AlertCorrelationRouter()
    router.register_service("redis_feature_store", owner_team="data-infra-oncall", depends_on=[])
    router.register_service("qdrant_vector_db", owner_team="search-infra-oncall", depends_on=[])
    router.register_service("triton_gpu_reranker", owner_team="ml-serving-oncall", depends_on=["qdrant_vector_db"])
    router.register_service("recsys_ranker_api", owner_team="ml-serving-oncall", depends_on=["redis_feature_store", "triton_gpu_reranker"])
    router.register_service("ml_api_gateway", owner_team="platform-sre-oncall", depends_on=["recsys_ranker_api"])

    incoming_alerts = [
        AlertEvent("ALT-01", "ml_api_gateway", "p99 latency > 500ms", AlertSeverity.CRITICAL),
        AlertEvent("ALT-02", "recsys_ranker_api", "Feature fetch timeout rate 42%", AlertSeverity.CRITICAL),
        AlertEvent("ALT-03", "redis_feature_store", "Primary cluster unreachable (OOM)", AlertSeverity.CRITICAL),
        AlertEvent("ALT-04", "triton_gpu_reranker", "Batch queue saturation warning", AlertSeverity.WARNING),
        AlertEvent("ALT-05", "redis_feature_store", "Health check probe failed", AlertSeverity.CRITICAL),
    ]
    print("Step 1: Processing 5 cascading production alerts through AlertCorrelationRouter:")
    for evt in incoming_alerts:
        decision = router.ingest_alert(evt)
        print(f"  [{decision['action']}] {evt.alert_id} ({evt.service}) -> {json.dumps(decision)}")

    print("\nConsolidated Incident & Alert Noise Reduction Report:")
    print(json.dumps(router.get_summary_report(), indent=2))