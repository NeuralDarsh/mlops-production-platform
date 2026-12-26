# MLOps Governance & Reproducibility: SHA-256 artifact hashing, DAG lineage edges, and blast-radius traversal

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

class ArtifactType(Enum):
    DATASET = "DATASET"
    FEATURE_SET = "FEATURE_SET"
    TRAINING_RUN = "TRAINING_RUN"
    MODEL_BINARY = "MODEL_BINARY"
    DEPLOYMENT = "DEPLOYMENT"

@dataclass
class ProvenanceNode:
    """Represents a single versioned artifact or execution run in the MLOps lineage DAG."""
    node_id: str
    artifact_type: ArtifactType
    version: str
    content_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "type": self.artifact_type.value,
            "version": self.version,
            "sha256": self.content_hash[:16] + "...",
            "metadata": self.metadata
        }

class ModelLineageProvenanceGraph:
    """
    Maintains a tamper-evident Directed Acyclic Graph (DAG) of datasets, features,
    training runs, model binaries, and production deployments.
    """
    def __init__(self):
        self._nodes: Dict[str, ProvenanceNode] = {}
        self._upstream: Dict[str, Set[str]] = {}   
        self._downstream: Dict[str, Set[str]] = {}  

    @staticmethod
    def compute_digest(payload: Any) -> str:
        """Computes a canonical SHA-256 content digest for any JSON-serializable object."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def register_node(
        self,
        node_id: str,
        artifact_type: ArtifactType,
        version: str,
        content_payload: Any,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ProvenanceNode:
        """Registers an immutable provenance node with its SHA-256 digest."""
        if node_id in self._nodes:
            raise ValueError(f"Provenance node '{node_id}' is already registered (immutable).")
        digest = self.compute_digest(content_payload)
        node = ProvenanceNode(
            node_id=node_id,
            artifact_type=artifact_type,
            version=version,
            content_hash=digest,
            metadata=dict(metadata) if metadata else {}
        )
        self._nodes[node_id] = node
        self._upstream[node_id] = set()
        self._downstream[node_id] = set()
        return node

    def _creates_cycle(self, parent_id: str, child_id: str) -> bool:
        """Checks whether adding parent_id -> child_id would introduce a cycle."""
        if parent_id == child_id:
            return True
        visited: Set[str] = set()
        queue = deque([child_id])
        while queue:
            curr = queue.popleft()
            if curr == parent_id:
                return True
            if curr not in visited:
                visited.add(curr)
                queue.extend(self._downstream.get(curr, set()))
        return False

    def link(self, parent_id: str, child_id: str):
        """Adds a causal lineage edge (parent_id -> child_id) after acyclicity check."""
        if parent_id not in self._nodes or child_id not in self._nodes:
            raise KeyError(f"Both '{parent_id}' and '{child_id}' must be registered before linking.")
        if self._creates_cycle(parent_id, child_id):
            raise ValueError(f"Lineage cycle detected: cannot link '{parent_id}' -> '{child_id}'.")
        self._downstream[parent_id].add(child_id)
        self._upstream[child_id].add(parent_id)

    def verify_integrity(self, node_id: str, observed_payload: Any) -> Dict[str, Any]:
        """Verifies that an artifact's current payload matches its recorded SHA-256 digest."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node '{node_id}'.")
        node = self._nodes[node_id]
        observed_digest = self.compute_digest(observed_payload)
        intact = (observed_digest == node.content_hash)
        return {
            "node_id": node_id,
            "integrity_status": "VERIFIED_INTACT" if intact else "TAMPER_DETECTED",
            "expected_sha256": node.content_hash[:16],
            "observed_sha256": observed_digest[:16],
            "match": intact
        }

    def trace_upstream_ancestry(self, node_id: str) -> List[Dict[str, Any]]:
        """Walks backward via BFS to return every upstream input that produced node_id."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node '{node_id}'.")
        visited: Set[str] = set()
        queue = deque(sorted(self._upstream[node_id]))
        ancestors: List[Dict[str, Any]] = []

        while queue:
            curr = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)
            ancestors.append(self._nodes[curr].to_dict())
            for parent in sorted(self._upstream[curr]):
                if parent not in visited:
                    queue.append(parent)
        return ancestors

    def trace_downstream_impact(self, node_id: str) -> List[Dict[str, Any]]:
        """Walks forward via BFS to find every artifact/deployment affected if node_id is faulty."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node '{node_id}'.")
        visited: Set[str] = set()
        queue = deque(sorted(self._downstream[node_id]))
        impacted: List[Dict[str, Any]] = []

        while queue:
            curr = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)
            impacted.append(self._nodes[curr].to_dict())
            for child in sorted(self._downstream[curr]):
                if child not in visited:
                    queue.append(child)
        return impacted

if __name__ == "__main__":
    print("--- MLOps Governance: Model Lineage & Provenance Graph Engine ---\n")
    graph = ModelLineageProvenanceGraph()

    raw_dataset = {"table": "transactions_2026_q4", "rows": 2500000, "schema_v": 4}
    graph.register_node("ds_txn_q4", ArtifactType.DATASET, "v4.0", raw_dataset, {"region": "ap-northeast-1"})
    graph.register_node("fs_fraud_agg", ArtifactType.FEATURE_SET, "v2.3", {"features": ["vel_1h", "amt_zscore"]})
    graph.register_node("run_xgb_081", ArtifactType.TRAINING_RUN, "r081", {"lr": 0.05, "max_depth": 6, "auc": 0.964})
    graph.register_node("mdl_fraud_v2", ArtifactType.MODEL_BINARY, "v2.1.0", {"format": "onnx", "size_mb": 14.8})
    graph.register_node("dep_prod_jp", ArtifactType.DEPLOYMENT, "live", {"endpoint": "/v1/fraud-score", "replicas": 6})
    graph.link("ds_txn_q4", "fs_fraud_agg")
    graph.link("fs_fraud_agg", "run_xgb_081")
    graph.link("run_xgb_081", "mdl_fraud_v2")
    graph.link("mdl_fraud_v2", "dep_prod_jp")

    print("Step 1: Tracing full upstream ancestry of production endpoint 'dep_prod_jp':")
    print(json.dumps(graph.trace_upstream_ancestry("dep_prod_jp"), indent=2))

    print("\nStep 2: Computing downstream blast radius if 'ds_txn_q4' is found corrupted:")
    print(json.dumps(graph.trace_downstream_impact("ds_txn_q4"), indent=2))

    print("\nStep 3: Cryptographic integrity verification (intact vs. silently modified):")
    print("Intact check  :", json.dumps(graph.verify_integrity("ds_txn_q4", raw_dataset)))
    tampered_dataset = {**raw_dataset, "rows": 2499912}
    print("Tampered check:", json.dumps(graph.verify_integrity("ds_txn_q4", tampered_dataset)))