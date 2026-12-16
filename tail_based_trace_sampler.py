# MLOps Observability & Cost Governance: Post-completion trace buffering, 100% error/outlier capture, and baseline sampling

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class BufferedSpan:
    """Represents an individual microservice span awaiting tail-sampling evaluation."""
    trace_id: str
    span_id: str
    service_name: str
    operation_name: str
    duration_ms: float
    is_root: bool = False
    has_error: bool = False
    error_message: Optional[str] = None
    tags: Dict[str, Any] = field(default_factory=dict)

class TailBasedTraceSampler:
    """
    Buffers distributed trace spans until trace completion, then applies tail-based
    sampling rules: 100% retention for errors and latency outliers, and deterministic
    probabilistic sampling for healthy baseline traces.
    """
    def __init__(
        self,
        latency_outlier_threshold_ms: float = 100.0,
        baseline_sample_rate: float = 0.10,
        max_buffer_traces: int = 1000
    ):
        if not (0.0 <= baseline_sample_rate <= 1.0):
            raise ValueError("baseline_sample_rate must be between 0.0 and 1.0.")
        if latency_outlier_threshold_ms <= 0:
            raise ValueError("latency_outlier_threshold_ms must be strictly positive.")

        self.latency_outlier_threshold_ms = latency_outlier_threshold_ms
        self.baseline_sample_rate = baseline_sample_rate
        self.max_buffer_traces = max_buffer_traces

        self._active_buffers: Dict[str, List[BufferedSpan]] = {}
        self.retained_traces: Dict[str, Dict[str, Any]] = {}
        self.total_traces_evaluated = 0
        self.retained_by_error = 0
        self.retained_by_latency = 0
        self.retained_by_baseline = 0
        self.dropped_healthy_traces = 0

    def _deterministic_hash_sample(self, trace_id: str) -> bool:
        """Deterministically maps trace_id to [0.0, 1.0) to check baseline sample inclusion."""
        if self.baseline_sample_rate <= 0.0:
            return False
        if self.baseline_sample_rate >= 1.0:
            return True
        digest = hashlib.sha256(trace_id.encode("utf-8")).hexdigest()
        bucket = (int(digest[:8], 16) % 10000) / 10000.0
        return bucket < self.baseline_sample_rate

    def ingest_span(self, span: BufferedSpan) -> Optional[Dict[str, Any]]:
        """
        Buffers an incoming span. When the root span arrives, evaluates the complete
        trace tree and emits the tail-sampling decision.
        """
        if span.trace_id not in self._active_buffers and len(self._active_buffers) >= self.max_buffer_traces:
            oldest_id = next(iter(self._active_buffers))
            self._finalize_trace(oldest_id, forced_eviction=True)

        self._active_buffers.setdefault(span.trace_id, []).append(span)

        if span.is_root:
            return self._finalize_trace(span.trace_id, forced_eviction=False)
        return None

    def _finalize_trace(self, trace_id: str, forced_eviction: bool = False) -> Dict[str, Any]:
        """Evaluates aggregated spans for a completed trace and decides KEEP vs. DROP."""
        spans = self._active_buffers.pop(trace_id, [])
        self.total_traces_evaluated += 1

        any_error = any(s.has_error for s in spans)
        root_spans = [s for s in spans if s.is_root]
        total_duration_ms = (
            max(s.duration_ms for s in root_spans)
            if root_spans
            else max((s.duration_ms for s in spans), default=0.0)
        )
        is_slow_outlier = total_duration_ms >= self.latency_outlier_threshold_ms

        decision = "DROP"
        reason = "HEALTHY_BASELINE_DROPPED"

        if any_error:
            decision = "KEEP"
            reason = "ERROR_TRACE_CAPTURED"
            self.retained_by_error += 1
        elif is_slow_outlier:
            decision = "KEEP"
            reason = f"LATENCY_OUTLIER (>={self.latency_outlier_threshold_ms}ms)"
            self.retained_by_latency += 1
        elif self._deterministic_hash_sample(trace_id):
            decision = "KEEP"
            reason = f"BASELINE_SAMPLE ({self.baseline_sample_rate * 100:.0f}%)"
            self.retained_by_baseline += 1
        else:
            self.dropped_healthy_traces += 1

        record = {
            "trace_id": trace_id,
            "decision": decision,
            "reason": reason,
            "span_count": len(spans),
            "total_duration_ms": round(total_duration_ms, 2),
            "has_error": any_error,
            "forced_eviction": forced_eviction
        }

        if decision == "KEEP":
            self.retained_traces[trace_id] = {
                **record,
                "services_involved": sorted(list({s.service_name for s in spans}))
            }

        return record

    def get_cost_savings_report(self) -> Dict[str, Any]:
        """Summarizes trace storage compression vs. 100% anomaly capture efficiency."""
        total_retained = len(self.retained_traces)
        reduction_pct = (
            round((self.dropped_healthy_traces / self.total_traces_evaluated) * 100.0, 2)
            if self.total_traces_evaluated > 0 else 0.0
        )
        return {
            "total_traces_evaluated": self.total_traces_evaluated,
            "total_traces_retained": total_retained,
            "dropped_healthy_traces": self.dropped_healthy_traces,
            "storage_volume_reduction_pct": reduction_pct,
            "retention_breakdown": {
                "errors_captured_100pct": self.retained_by_error,
                "latency_outliers_captured_100pct": self.retained_by_latency,
                "healthy_baseline_sampled": self.retained_by_baseline
            }
        }

if __name__ == "__main__":
    print("--- MLOps Observability Governance: Tail-Based Trace Sampler ---\n")

    sampler = TailBasedTraceSampler(
        latency_outlier_threshold_ms=100.0,
        baseline_sample_rate=0.05  
    )

    print("Step 1: Streaming 100 multi-hop inference traces (95 healthy, 3 slow outliers, 2 downstream errors):")
    for idx in range(1, 101):
        tid = f"trace_prod_{idx:04d}"

        sampler.ingest_span(BufferedSpan(
            trace_id=tid,
            span_id=f"span_fs_{idx}",
            service_name="redis_feature_store",
            operation_name="GET_FEATURES",
            duration_ms=6.5
        ))

        if idx in (27, 84):
            sampler.ingest_span(BufferedSpan(
                trace_id=tid,
                span_id=f"span_gpu_{idx}",
                service_name="triton_model_server",
                operation_name="INFER_BATCH",
                duration_ms=42.0,
                has_error=True,
                error_message="CUDA_DEVICE_ASSERT"
            ))
            root_dur = 52.0
        elif idx in (14, 53, 91):
            sampler.ingest_span(BufferedSpan(
                trace_id=tid,
                span_id=f"span_gpu_{idx}",
                service_name="triton_model_server",
                operation_name="INFER_BATCH",
                duration_ms=165.0
            ))
            root_dur = 178.0
        else:
            sampler.ingest_span(BufferedSpan(
                trace_id=tid,
                span_id=f"span_gpu_{idx}",
                service_name="triton_model_server",
                operation_name="INFER_BATCH",
                duration_ms=14.0
            ))
            root_dur = 22.5
        decision = sampler.ingest_span(BufferedSpan(
            trace_id=tid,
            span_id=f"span_gw_{idx}",
            service_name="ml_api_gateway",
            operation_name="POST /v1/predict",
            duration_ms=root_dur,
            is_root=True
        ))

        if decision and decision["decision"] == "KEEP":
            print(f"[RETAINED] {tid} -> Reason: {decision['reason']} (Duration: {decision['total_duration_ms']}ms)")

    print("\nTail-Based Sampling Cost Reduction & Anomaly Capture Report:")
    print(json.dumps(sampler.get_cost_savings_report(), indent=2))