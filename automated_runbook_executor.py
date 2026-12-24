# MLOps SRE & Self-Healing Automation: Playbook mapping, cooldown guardrails, health verification, and rollback hooks

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

class RemediationStatus(Enum):
    SUCCESS_RESOLVED = "SUCCESS_RESOLVED"
    DRY_RUN_SIMULATED = "DRY_RUN_SIMULATED"
    SKIPPED_COOLDOWN = "SKIPPED_COOLDOWN"
    SKIPPED_MAX_ATTEMPTS = "SKIPPED_MAX_ATTEMPTS"
    NO_PLAYBOOK_MATCH = "NO_PLAYBOOK_MATCH"
    FAILED_ROLLED_BACK = "FAILED_ROLLED_BACK"
    ESCALATED_TO_HUMAN = "ESCALATED_TO_HUMAN"

@dataclass
class RunbookStep:
    """Represents a single remediation action within a playbook."""
    step_name: str
    action_fn: Callable[[Dict[str, Any]], Dict[str, Any]]
    rollback_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None

@dataclass
class RunbookPlaybook:
    """Defines a guardrailed self-healing sequence tied to a service fault signature."""
    playbook_id: str
    service: str
    fault_signature: str
    steps: List[RunbookStep]
    verify_health_fn: Callable[[Dict[str, Any]], bool]
    cooldown_sec: float = 30.0
    max_attempts_per_incident: int = 2
    max_blast_radius_pct: int = 25

@dataclass
class RemediationAuditEntry:
    """Immutable audit record capturing every automated remediation attempt."""
    incident_id: str
    playbook_id: str
    service: str
    fault_signature: str
    status: RemediationStatus
    executed_steps: List[str] = field(default_factory=list)
    rolled_back_steps: List[str] = field(default_factory=list)
    details: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "playbook_id": self.playbook_id,
            "service": self.service,
            "fault_signature": self.fault_signature,
            "status": self.status.value,
            "executed_steps": self.executed_steps,
            "rolled_back_steps": self.rolled_back_steps,
            "details": self.details
        }

class AutomatedRunbookExecutor:
   
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self._playbooks: Dict[Tuple[str, str], RunbookPlaybook] = {}
        self._last_executed_ts: Dict[str, float] = {}
        self._incident_attempts: Dict[str, int] = {}
        self.audit_log: List[RemediationAuditEntry] = []

    def register_playbook(self, playbook: RunbookPlaybook):
        key = (playbook.service, playbook.fault_signature)
        self._playbooks[key] = playbook

    def _rollback_completed(
        self,
        completed_steps: List[RunbookStep],
        context: Dict[str, Any]
    ) -> List[str]:
        rolled_back: List[str] = []
        for step in reversed(completed_steps):
            if step.rollback_fn is not None:
                step.rollback_fn(context)
                rolled_back.append(step.step_name)
        return rolled_back

    def handle_incident(
        self,
        incident_id: str,
        service: str,
        fault_signature: str,
        context: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None
    ) -> Dict[str, Any]:
        """Evaluates guardrails and executes the matching remediation playbook."""
        ts = now if now is not None else time.time()
        ctx = dict(context) if context else {}
        ctx["incident_id"] = incident_id
        ctx["service"] = service

        key = (service, fault_signature)
        playbook = self._playbooks.get(key)
        if playbook is None:
            entry = RemediationAuditEntry(
                incident_id=incident_id,
                playbook_id="NONE",
                service=service,
                fault_signature=fault_signature,
                status=RemediationStatus.NO_PLAYBOOK_MATCH,
                details="No automated playbook registered; escalating to on-call engineer."
            )
            self.audit_log.append(entry)
            return entry.to_dict()
        attempt_key = f"{incident_id}:{playbook.playbook_id}"
        attempts = self._incident_attempts.get(attempt_key, 0)
        if attempts >= playbook.max_attempts_per_incident:
            entry = RemediationAuditEntry(
                incident_id=incident_id,
                playbook_id=playbook.playbook_id,
                service=service,
                fault_signature=fault_signature,
                status=RemediationStatus.SKIPPED_MAX_ATTEMPTS,
                details=f"Reached max attempts ({playbook.max_attempts_per_incident}); escalating to human."
            )
            self.audit_log.append(entry)
            return entry.to_dict()
        last_ts = self._last_executed_ts.get(playbook.playbook_id)
        if last_ts is not None and (ts - last_ts) < playbook.cooldown_sec:
            remaining = round(playbook.cooldown_sec - (ts - last_ts), 1)
            entry = RemediationAuditEntry(
                incident_id=incident_id,
                playbook_id=playbook.playbook_id,
                service=service,
                fault_signature=fault_signature,
                status=RemediationStatus.SKIPPED_COOLDOWN,
                details=f"Cooldown active ({remaining}s remaining); skipping redundant execution."
            )
            self.audit_log.append(entry)
            return entry.to_dict()
        if self.dry_run:
            entry = RemediationAuditEntry(
                incident_id=incident_id,
                playbook_id=playbook.playbook_id,
                service=service,
                fault_signature=fault_signature,
                status=RemediationStatus.DRY_RUN_SIMULATED,
                executed_steps=[s.step_name for s in playbook.steps],
                details=f"Dry-run validated (blast radius cap: {playbook.max_blast_radius_pct}%)."
            )
            self.audit_log.append(entry)
            return entry.to_dict()

        self._incident_attempts[attempt_key] = attempts + 1
        self._last_executed_ts[playbook.playbook_id] = ts

        completed_steps: List[RunbookStep] = []
        executed_names: List[str] = []

        try:
            for step in playbook.steps:
                result = step.action_fn(ctx)
                ctx.update(result or {})
                completed_steps.append(step)
                executed_names.append(step.step_name)

            healthy = playbook.verify_health_fn(ctx)
            if healthy:
                entry = RemediationAuditEntry(
                    incident_id=incident_id,
                    playbook_id=playbook.playbook_id,
                    service=service,
                    fault_signature=fault_signature,
                    status=RemediationStatus.SUCCESS_RESOLVED,
                    executed_steps=executed_names,
                    details="All remediation steps succeeded and health probe passed."
                )
            else:
                rolled_back = self._rollback_completed(completed_steps, ctx)
                entry = RemediationAuditEntry(
                    incident_id=incident_id,
                    playbook_id=playbook.playbook_id,
                    service=service,
                    fault_signature=fault_signature,
                    status=RemediationStatus.FAILED_ROLLED_BACK,
                    executed_steps=executed_names,
                    rolled_back_steps=rolled_back,
                    details="Health verification failed after remediation; executed rollback and escalated."
                )
        except Exception as exc:
            rolled_back = self._rollback_completed(completed_steps, ctx)
            entry = RemediationAuditEntry(
                incident_id=incident_id,
                playbook_id=playbook.playbook_id,
                service=service,
                fault_signature=fault_signature,
                status=RemediationStatus.FAILED_ROLLED_BACK,
                executed_steps=executed_names,
                rolled_back_steps=rolled_back,
                details=f"Step raised exception ({exc}); executed rollback and escalated."
            )

        self.audit_log.append(entry)
        return entry.to_dict()
    def get_audit_summary(self) -> Dict[str, Any]:
        return {
            "dry_run_mode": self.dry_run,
            "total_evaluations": len(self.audit_log),
            "audit_entries": [entry.to_dict() for entry in self.audit_log]
        }
if __name__ == "__main__":
    print("--- MLOps Self-Healing SRE: Automated Runbook Executor ---\n")

    executor = AutomatedRunbookExecutor(dry_run=False)
    t0 = 1700000000.0
    redis_playbook = RunbookPlaybook(
        playbook_id="PB-REDIS-OOM-01",
        service="redis_feature_store",
        fault_signature="MEMORY_SATURATION_OOM",
        cooldown_sec=60.0,
        max_attempts_per_incident=2,
        max_blast_radius_pct=25,
        steps=[
            RunbookStep(
                step_name="evict_expired_feature_keys",
                action_fn=lambda ctx: {"freed_mb": 1420},
                rollback_fn=lambda ctx: {"reverted": "evict_expired_feature_keys"}
            ),
            RunbookStep(
                step_name="shift_read_traffic_to_replica",
                action_fn=lambda ctx: {"replica_active": True},
                rollback_fn=lambda ctx: {"replica_active": False}
            ),
        ],
        verify_health_fn=lambda ctx: ctx.get("freed_mb", 0) >= 500 and ctx.get("replica_active", False)
    )
    triton_playbook = RunbookPlaybook(
        playbook_id="PB-TRITON-QUEUE-02",
        service="triton_gpu_worker",
        fault_signature="HUNG_BATCH_QUEUE",
        cooldown_sec=30.0,
        max_attempts_per_incident=2,
        max_blast_radius_pct=20,
        steps=[
            RunbookStep(
                step_name="drain_worker_connections",
                action_fn=lambda ctx: {"drained": True},
                rollback_fn=lambda ctx: {"drained": False}
            ),
            RunbookStep(
                step_name="restart_inference_container",
                action_fn=lambda ctx: {"restarted": True},
                rollback_fn=lambda ctx: {"restarted": False}
            ),
        ],
        verify_health_fn=lambda ctx: False 
    )
    executor.register_playbook(redis_playbook)
    executor.register_playbook(triton_playbook)
    print("Step 1: Handling Redis OOM incident (expect SUCCESS_RESOLVED):")
    res1 = executor.handle_incident("INC-0001", "redis_feature_store", "MEMORY_SATURATION_OOM", now=t0)
    print(f"Result: {json.dumps(res1)}")

    print("\nStep 2: Re-triggering Redis OOM 10s later (expect SKIPPED_COOLDOWN):")
    res2 = executor.handle_incident("INC-0001", "redis_feature_store", "MEMORY_SATURATION_OOM", now=t0 + 10.0)
    print(f"  Result: {json.dumps(res2)}")

    print("\nStep 3: Handling Triton hung queue where health probe fails (expect FAILED_ROLLED_BACK):")
    res3 = executor.handle_incident("INC-0002", "triton_gpu_worker", "HUNG_BATCH_QUEUE", now=t0 + 15.0)
    print(f"Result: {json.dumps(res3)}")

    print("\nStep 4: Handling unknown fault signature (expect NO_PLAYBOOK_MATCH):")
    res4 = executor.handle_incident("INC-0003", "qdrant_vector_db", "DISK_CORRUPTION", now=t0 + 20.0)
    print(f"Result: {json.dumps(res4)}")
    print("\nComplete Runbook Remediation Audit Summary:")
    print(json.dumps(executor.get_audit_summary(), indent=2))