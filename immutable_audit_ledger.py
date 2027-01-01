# MLOps Governance & Security: Append-only SHA-256 hash chaining, tamper detection, and audit queries

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class AuditEntry:
    """Represents a single immutable governance event inside a hash-chained ledger."""
    seq: int
    timestamp: float
    actor: str
    action: str
    target_artifact: str
    payload: Dict[str, Any]
    previous_hash: str
    entry_hash: str = ""

    def compute_hash(self) -> str:
        """Computes the deterministic SHA-256 digest covering all entry fields."""
        canonical = json.dumps(
            {
                "seq": self.seq,
                "timestamp": round(self.timestamp, 6),
                "actor": self.actor,
                "action": self.action,
                "target_artifact": self.target_artifact,
                "payload": self.payload,
                "previous_hash": self.previous_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": round(self.timestamp, 6),
            "actor": self.actor,
            "action": self.action,
            "target_artifact": self.target_artifact,
            "payload": self.payload,
            "previous_hash": self.previous_hash[:16] + "...",
            "entry_hash": self.entry_hash[:16] + "...",
        }

class ImmutableAuditLedger:
    """
    Append-only compliance ledger linking MLOps lifecycle events via SHA-256
    hash chaining so any retroactive edit or deletion is immediately detected.
    """
    GENESIS_HASH = "0" * 64

    def __init__(self, ledger_name: str):
        self.ledger_name = ledger_name
        self._entries: List[AuditEntry] = []

    def append_event(
        self,
        actor: str,
        action: str,
        target_artifact: str,
        payload: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> AuditEntry:
        """Appends a new cryptographically chained governance event."""
        prev_hash = self._entries[-1].entry_hash if self._entries else self.GENESIS_HASH
        entry = AuditEntry(
            seq=len(self._entries),
            timestamp=timestamp if timestamp is not None else time.time(),
            actor=actor,
            action=action,
            target_artifact=target_artifact,
            payload=dict(payload) if payload else {},
            previous_hash=prev_hash,
        )
        entry.entry_hash = entry.compute_hash()
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> Dict[str, Any]:
        """Walks the entire ledger from genesis to head to detect any tampering."""
        expected_prev = self.GENESIS_HASH
        tampered_entries: List[Dict[str, Any]] = []

        for idx, entry in enumerate(self._entries):
            issues: List[str] = []
            if entry.seq != idx:
                issues.append(f"Sequence mismatch (expected {idx}, got {entry.seq})")
            if entry.previous_hash != expected_prev:
                issues.append("Broken previous_hash chain link")
            recomputed = entry.compute_hash()
            if entry.entry_hash != recomputed:
                issues.append("Payload/hash mismatch (entry modified)")

            if issues:
                tampered_entries.append({"seq": entry.seq, "target": entry.target_artifact, "issues": issues})

            expected_prev = entry.entry_hash

        intact = len(tampered_entries) == 0
        return {
            "ledger_name": self.ledger_name,
            "total_entries": len(self._entries),
            "integrity_status": "VERIFIED_INTACT" if intact else "TAMPER_DETECTED",
            "chain_head_hash": (self._entries[-1].entry_hash[:16] + "...") if self._entries else self.GENESIS_HASH[:16],
            "violations": tampered_entries,
        }

    def query(
        self,
        actor: Optional[str] = None,
        action: Optional[str] = None,
        target_artifact: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Filters audit entries by actor, action, or target artifact."""
        matches = []
        for entry in self._entries:
            if actor is not None and entry.actor != actor:
                continue
            if action is not None and entry.action != action:
                continue
            if target_artifact is not None and entry.target_artifact != target_artifact:
                continue
            matches.append(entry.to_dict())
        return matches

if __name__ == "__main__":
    print("--- MLOps Governance: Hash-Chained Immutable Audit Ledger ---\n")

    ledger = ImmutableAuditLedger("mlops_prod_governance_ledger")
    t0 = 1767225600.0

    ledger.append_event(
        actor="ci-pipeline-bot",
        action="MODEL_REGISTERED",
        target_artifact="fraud_risk_xgb@v2.1.0",
        payload={"sha256": "a3f8c9e12b4d5678", "roc_auc": 0.964},
        timestamp=t0,
    )
    ledger.append_event(
        actor="fairness-gate",
        action="GOVERNANCE_APPROVED",
        target_artifact="fraud_risk_xgb@v2.1.0",
        payload={"disparate_impact_ratio": 0.94, "verdict": "APPROVED_FAIR"},
        timestamp=t0 + 120,
    )
    ledger.append_event(
        actor="release-manager",
        action="PROMOTED_TO_PROD",
        target_artifact="fraud_risk_xgb@v2.1.0",
        payload={"cluster": "ap-northeast-1", "canary_pct": 100},
        timestamp=t0 + 300,
    )
    print("Step 1: Verifying intact audit chain:")
    print(json.dumps(ledger.verify_chain(), indent=2))

    print("\nStep 2: Querying history for 'fraud_risk_xgb@v2.1.0':")
    print(json.dumps(ledger.query(target_artifact="fraud_risk_xgb@v2.1.0"), indent=2))

    print("\nStep 3: Simulating silent tampering on entry #1 (changing disparate_impact_ratio):")
    ledger._entries[1].payload["disparate_impact_ratio"] = 0.72
    print(json.dumps(ledger.verify_chain(), indent=2))