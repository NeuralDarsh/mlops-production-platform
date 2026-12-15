# MLOps Observability & APM: W3C traceparent propagation, causal span trees, and self-time bottleneck attribution

import json
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

@dataclass
class SpanRecord:
    """Represents a single timed operation within a distributed inference trace."""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    service_name: str
    operation_name: str
    start_ns: int
    end_ns: int = 0
    status: str = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round((self.end_ns - self.start_ns) / 1_000_000.0, 3)

    def to_w3c_traceparent(self, sampled: bool = True) -> str:
        """Formats W3C Trace-Context header: version-trace_id-parent_id-trace_flags."""
        flags = "01" if sampled else "00"
        return f"00-{self.trace_id}-{self.span_id}-{flags}"


class DistributedTraceProfiler:
    """
    Collects distributed spans across MLOps microservices, propagates W3C traceparent
    headers, and computes exclusive self-time attribution to isolate latency bottlenecks.
    """
    def __init__(self):
        self._traces: Dict[str, List[SpanRecord]] = {}

    @staticmethod
    def generate_trace_id() -> str:
        return secrets.token_hex(16)  

    @staticmethod
    def generate_span_id() -> str:
        return secrets.token_hex(8)   

    @staticmethod
    def parse_w3c_traceparent(header_value: str) -> Tuple[str, str, bool]:
        """Parses an incoming W3C traceparent header into (trace_id, parent_span_id, sampled)."""
        parts = header_value.strip().split("-")
        if len(parts) != 4 or parts[0] != "00" or len(parts[1]) != 32 or len(parts[2]) != 16:
            raise ValueError(f"Invalid W3C traceparent header: '{header_value}'")
        trace_id = parts[1]
        parent_span_id = parts[2]
        sampled = (int(parts[3], 16) & 0x01) == 1
        return trace_id, parent_span_id, sampled

    @contextmanager
    def start_span(
        self,
        service_name: str,
        operation_name: str,
        trace_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None
    ) -> Generator[SpanRecord, None, None]:
        """Context manager recording span lifecycle, attributes, and error status."""
        active_trace_id = trace_id or self.generate_trace_id()
        span = SpanRecord(
            trace_id=active_trace_id,
            span_id=self.generate_span_id(),
            parent_span_id=parent_span_id,
            service_name=service_name,
            operation_name=operation_name,
            start_ns=time.perf_counter_ns(),
            attributes=dict(attributes) if attributes else {}
        )
        self._traces.setdefault(active_trace_id, []).append(span)

        try:
            yield span
        except Exception as exc:
            span.status = f"ERROR: {exc}"
            raise
        finally:
            span.end_ns = time.perf_counter_ns()

    def analyze_trace(self, trace_id: str) -> Dict[str, Any]:
        """
        Reconstructs the causal span tree, computes exclusive self-time per span,
        and identifies the primary latency bottleneck service.
        """
        spans = self._traces.get(trace_id)
        if not spans:
            raise KeyError(f"No recorded spans found for trace_id '{trace_id}'.")

        span_map: Dict[str, SpanRecord] = {s.span_id: s for s in spans}
        children_map: Dict[str, List[SpanRecord]] = {s.span_id: [] for s in spans}
        root_spans: List[SpanRecord] = []

        for s in spans:
            if s.parent_span_id and s.parent_span_id in children_map:
                children_map[s.parent_span_id].append(s)
            else:
                root_spans.append(s)

        total_trace_ms = max((s.duration_ms for s in root_spans), default=0.0)
        enriched_spans: List[Dict[str, Any]] = []
        bottleneck_span: Optional[Dict[str, Any]] = None

        for s in sorted(spans, key=lambda x: x.start_ns):
            child_sum_ms = sum(c.duration_ms for c in children_map[s.span_id])
            self_time_ms = round(max(0.0, s.duration_ms - child_sum_ms), 3)
            share_pct = round((self_time_ms / total_trace_ms) * 100.0, 1) if total_trace_ms > 0 else 0.0

            entry = {
                "span_id": s.span_id,
                "parent_span_id": s.parent_span_id,
                "service": s.service_name,
                "operation": s.operation_name,
                "total_duration_ms": s.duration_ms,
                "exclusive_self_time_ms": self_time_ms,
                "trace_time_share_pct": share_pct,
                "status": s.status,
                "attributes": s.attributes
            }
            enriched_spans.append(entry)

            if bottleneck_span is None or self_time_ms > bottleneck_span["exclusive_self_time_ms"]:
                bottleneck_span = entry

        return {
            "trace_id": trace_id,
            "span_count": len(spans),
            "end_to_end_latency_ms": total_trace_ms,
            "primary_bottleneck": {
                "service": bottleneck_span["service"] if bottleneck_span else None,
                "operation": bottleneck_span["operation"] if bottleneck_span else None,
                "exclusive_self_time_ms": bottleneck_span["exclusive_self_time_ms"] if bottleneck_span else 0.0,
                "share_pct": bottleneck_span["trace_time_share_pct"] if bottleneck_span else 0.0
            },
            "spans": enriched_spans
        }

if __name__ == "__main__":
    print("--- MLOps APM & Observability: W3C Distributed Trace Profiler ---\n")

    tracer = DistributedTraceProfiler()

    print("Simulating multi-hop MLOps inference request across 4 microservices:")
    with tracer.start_span("ml_api_gateway", "POST /v1/recommend", attributes={"tenant": "prod_jp"}) as root_span:
        time.sleep(0.005)  
        inbound_header = root_span.to_w3c_traceparent()
        print(f"Propagating W3C Header -> traceparent: {inbound_header}")

        t_id, p_id, _ = tracer.parse_w3c_traceparent(inbound_header)
        with tracer.start_span(
            "redis_feature_store",
            "HGETALL user_profile:8841",
            trace_id=t_id,
            parent_span_id=p_id,
            attributes={"cache_hit": True}
        ):
            time.sleep(0.008)  
        with tracer.start_span(
            "qdrant_vector_search",
            "ANN_SEARCH top_k=50",
            trace_id=t_id,
            parent_span_id=p_id,
            attributes={"index": "items_768d"}
        ) as vec_span:
            time.sleep(0.012)  
            with tracer.start_span(
                "triton_gpu_reranker",
                "FORWARD cross_encoder_fp16",
                trace_id=t_id,
                parent_span_id=vec_span.span_id,
                attributes={"batch_size": 50, "gpu": "A10G"}
            ):
                time.sleep(0.035)  

    report = tracer.analyze_trace(root_span.trace_id)
    print("\nDistributed Trace & Critical-Path Bottleneck Attribution Report:")
    print(json.dumps(report, indent=2))