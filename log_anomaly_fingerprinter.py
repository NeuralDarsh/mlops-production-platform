# MLOps Observability & Log Governance: Template extraction, SHA-256 fingerprinting, and burst suppression

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

NORMALIZATION_RULES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP_ADDR>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX_ADDR>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"), "<TIMESTAMP>"),
    (re.compile(r"user_id=[a-zA-Z0-9_-]+"), "user_id=<USER_ID>"),
    (re.compile(r"trace_id=[0-9a-fA-F]+"), "trace_id=<TRACE_ID>"),
    (re.compile(r"\b\d+\.\d+\b"), "<FLOAT>"),
    (re.compile(r"\b\d+\b"), "<NUM>"),
]

@dataclass
class FingerprintCluster:
    """Tracks aggregated occurrences and suppression state for one unique log signature."""
    fingerprint: str
    service: str
    level: str
    template: str
    first_seen_ts: float
    last_seen_ts: float
    last_emitted_ts: float
    total_count: int = 1
    suppressed_count: int = 0
    sample_raw_message: str = ""
    sample_trace_ids: List[str] = field(default_factory=list)

class LogAnomalyFingerprinter:
    """
    Normalizes high-volume structured logs into canonical templates, computes stable
    SHA-256 fingerprints, and suppresses redundant duplicate bursts within a cooldown window.
    """
    def __init__(self, suppression_window_sec: float = 10.0, max_sample_traces: int = 3):
        if suppression_window_sec < 0:
            raise ValueError("suppression_window_sec must be non-negative.")
        self.suppression_window_sec = suppression_window_sec
        self.max_sample_traces = max_sample_traces
        self.clusters: Dict[str, FingerprintCluster] = {}
        self.total_ingested = 0
        self.total_emitted = 0
        self.total_suppressed = 0

    @staticmethod
    def extract_template(message: str) -> str:
        """Replaces volatile runtime tokens with canonical placeholders."""
        normalized = message.strip()
        for pattern, placeholder in NORMALIZATION_RULES:
            normalized = pattern.sub(placeholder, normalized)
        return re.sub(r"\s+", " ", normalized)

    @staticmethod
    def compute_fingerprint(service: str, level: str, template: str) -> str:
        """Generates a deterministic 16-char SHA-256 signature for grouping."""
        payload = f"{service}|{level.upper()}|{template}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def ingest(
        self,
        service: str,
        level: str,
        message: str,
        trace_id: Optional[str] = None,
        timestamp: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Processes one structured log event and returns emission decision:
        - First seen or cooldown expired -> EMIT
        - Within suppression window -> SUPPRESS
        """
        ts = timestamp if timestamp is not None else time.time()
        self.total_ingested += 1
        lvl = level.upper()
        template = self.extract_template(message)
        fp = self.compute_fingerprint(service, lvl, template)

        if fp not in self.clusters:
            traces = [trace_id] if trace_id else []
            self.clusters[fp] = FingerprintCluster(
                fingerprint=fp,
                service=service,
                level=lvl,
                template=template,
                first_seen_ts=ts,
                last_seen_ts=ts,
                last_emitted_ts=ts,
                total_count=1,
                suppressed_count=0,
                sample_raw_message=message,
                sample_trace_ids=traces
            )
            self.total_emitted += 1
            return {
                "action": "EMIT_NEW_FINGERPRINT",
                "fingerprint": fp,
                "service": service,
                "level": lvl,
                "template": template,
                "occurrence_count": 1
            }

        cluster = self.clusters[fp]
        cluster.last_seen_ts = ts
        cluster.total_count += 1

        if trace_id and trace_id not in cluster.sample_trace_ids and len(cluster.sample_trace_ids) < self.max_sample_traces:
            cluster.sample_trace_ids.append(trace_id)

        if (ts - cluster.last_emitted_ts) >= self.suppression_window_sec:
            cluster.last_emitted_ts = ts
            self.total_emitted += 1
            return {
                "action": "EMIT_PERIODIC_SUMMARY",
                "fingerprint": fp,
                "service": service,
                "level": lvl,
                "template": template,
                "occurrence_count": cluster.total_count,
                "suppressed_since_last_emit": cluster.suppressed_count
            }

        cluster.suppressed_count += 1
        self.total_suppressed += 1
        return {
            "action": "SUPPRESS_DUPLICATE",
            "fingerprint": fp,
            "occurrence_count": cluster.total_count
        }

    def get_triage_report(self) -> Dict[str, Any]:
        """Generates a ranked deduplicated error summary and compression metrics."""
        reduction_pct = (
            round((self.total_suppressed / self.total_ingested) * 100.0, 2)
            if self.total_ingested > 0 else 0.0
        )
        ranked = sorted(self.clusters.values(), key=lambda c: c.total_count, reverse=True)
        return {
            "total_logs_ingested": self.total_ingested,
            "total_logs_emitted": self.total_emitted,
            "total_logs_suppressed": self.total_suppressed,
            "log_volume_reduction_pct": reduction_pct,
            "unique_fingerprints": len(self.clusters),
            "top_error_signatures": [
                {
                    "fingerprint": c.fingerprint,
                    "service": c.service,
                    "level": c.level,
                    "template": c.template,
                    "total_count": c.total_count,
                    "suppressed_count": c.suppressed_count,
                    "sample_trace_ids": c.sample_trace_ids
                }
                for c in ranked
            ]
        }
if __name__ == "__main__":
    print("--- MLOps Log Governance: Structured Log Fingerprinter & Deduplicator ---\n")

    engine = LogAnomalyFingerprinter(suppression_window_sec=10.0)
    t0 = 1700000000.0

    raw_logs = [
        ("redis_feature_store", "ERROR", "Timeout connecting to 10.0.4.12:6379 for user_id=u_101 after 502.4ms", "tr_001", t0),
        ("redis_feature_store", "ERROR", "Timeout connecting to 10.0.4.19:6379 for user_id=u_204 after 511.8ms", "tr_002", t0 + 0.4),
        ("redis_feature_store", "ERROR", "Timeout connecting to 10.0.4.25:6379 for user_id=u_309 after 498.1ms", "tr_003", t0 + 0.9),
        ("triton_gpu_worker", "ERROR", "CUDA OOM allocating 0x7f4a2c00 for request 550e8400-e29b-41d4-a716-446655440000", "tr_004", t0 + 1.2),
        ("triton_gpu_worker", "ERROR", "CUDA OOM allocating 0x7f9b8d10 for request 123e4567-e89b-12d3-a456-426614174000", "tr_005", t0 + 2.1),
        ("redis_feature_store", "ERROR", "Timeout connecting to 10.0.4.31:6379 for user_id=u_882 after 505.0ms", "tr_006", t0 + 11.5),
    ]

    print("Ingesting 6 high-cardinality production error logs:")
    for svc, lvl, msg, tid, ts in raw_logs:
        decision = engine.ingest(svc, lvl, msg, trace_id=tid, timestamp=ts)
        print(f"  [{decision['action']}] fp={decision['fingerprint']} | count={decision['occurrence_count']}")

    print("\nDeduplicated Log Triage & Cost Reduction Report:")
    print(json.dumps(engine.get_triage_report(), indent=2))