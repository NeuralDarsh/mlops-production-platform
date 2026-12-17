# MLOps Observability & Telemetry Correlation: Cumulative histograms, trace_id exemplars, and OpenMetrics export

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class TraceExemplar:
    """Representative trace pointer linked directly to a metric bucket or counter."""
    trace_id: str
    span_id: str
    value: float
    timestamp: float
    labels: Dict[str, str] = field(default_factory=dict)

    def to_openmetrics(self) -> str:
        label_pairs = [f'trace_id="{self.trace_id}"', f'span_id="{self.span_id}"']
        for k, v in sorted(self.labels.items()):
            label_pairs.append(f'{k}="{v}"')
        return f'# {{{",".join(label_pairs)}}} {self.value:.3f} {self.timestamp:.3f}'

class ExemplarHistogram:
    """
    Prometheus/OpenMetrics-style cumulative histogram that attaches representative
    distributed trace exemplars to individual latency buckets.
    """
    def __init__(self, metric_name: str, buckets_ms: Optional[List[float]] = None):
        self.metric_name = metric_name
        raw_buckets = sorted(buckets_ms or [10.0, 25.0, 50.0, 100.0, 250.0])
        self.bounds: List[float] = raw_buckets + [float("inf")]

        self.bucket_counts: Dict[float, int] = {b: 0 for b in self.bounds}
        self.bucket_exemplars: Dict[float, Optional[TraceExemplar]] = {b: None for b in self.bounds}
        self.total_count = 0
        self.total_sum = 0.0

    def observe(
        self,
        value_ms: float,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        is_error: bool = False,
        labels: Optional[Dict[str, str]] = None,
        timestamp: Optional[float] = None
    ):
        """Records a latency sample, updates cumulative buckets, and links a trace exemplar."""
        ts = timestamp if timestamp is not None else time.time()
        self.total_count += 1
        self.total_sum += value_ms

        tightest_bound = next(b for b in self.bounds if value_ms <= b)

        for bound in self.bounds:
            if value_ms <= bound:
                self.bucket_counts[bound] += 1

        if trace_id and span_id:
            existing = self.bucket_exemplars[tightest_bound]
            merged_labels = dict(labels) if labels else {}
            if is_error:
                merged_labels["error"] = "true"

            should_replace = (
                existing is None
                or (is_error and existing.labels.get("error") != "true")
                or (value_ms >= existing.value and existing.labels.get("error") != "true")
            )
            if should_replace:
                self.bucket_exemplars[tightest_bound] = TraceExemplar(
                    trace_id=trace_id,
                    span_id=span_id,
                    value=value_ms,
                    timestamp=ts,
                    labels=merged_labels
                )

    def render_openmetrics(self, service_label: str) -> str:
        """Exports histogram buckets and linked trace exemplars in OpenMetrics text format."""
        lines: List[str] = [
            f"# TYPE {self.metric_name} histogram",
            f"# UNIT {self.metric_name} milliseconds"
        ]
        for bound in self.bounds:
            le_str = "+Inf" if bound == float("inf") else f"{bound:g}"
            count = self.bucket_counts[bound]
            base = f'{self.metric_name}_bucket{{service="{service_label}",le="{le_str}"}} {count}'
            ex = self.bucket_exemplars[bound]
            if ex:
                lines.append(f"{base} {ex.to_openmetrics()}")
            else:
                lines.append(base)

        lines.append(f'{self.metric_name}_sum{{service="{service_label}"}} {self.total_sum:.2f}')
        lines.append(f'{self.metric_name}_count{{service="{service_label}"}} {self.total_count}')
        return "\n".join(lines)

    def summary(self) -> Dict[str, Any]:
        avg_ms = round(self.total_sum / self.total_count, 2) if self.total_count > 0 else 0.0
        exemplar_map = {}
        for bound, ex in self.bucket_exemplars.items():
            if ex:
                key = "+Inf" if bound == float("inf") else f"<={bound:g}ms"
                exemplar_map[key] = {
                    "trace_id": ex.trace_id,
                    "span_id": ex.span_id,
                    "observed_ms": round(ex.value, 2),
                    "labels": ex.labels
                }
        return {
            "metric_name": self.metric_name,
            "total_observations": self.total_count,
            "mean_latency_ms": avg_ms,
            "linked_bucket_exemplars": exemplar_map
        }

class MetricsExemplarRegistry:
    """Manages per-service exemplar-enabled histograms for unified metric-to-trace correlation."""
    def __init__(self):
        self._histograms: Dict[Tuple[str, str], ExemplarHistogram] = {}

    def register_histogram(self, service: str, metric_name: str, buckets_ms: Optional[List[float]] = None):
        self._histograms[(service, metric_name)] = ExemplarHistogram(metric_name, buckets_ms)

    def record_inference(
        self,
        service: str,
        metric_name: str,
        latency_ms: float,
        trace_id: str,
        span_id: str,
        is_error: bool = False,
        labels: Optional[Dict[str, str]] = None
    ):
        key = (service, metric_name)
        if key not in self._histograms:
            raise KeyError(f"Unregistered metric '{metric_name}' for service '{service}'.")
        self._histograms[key].observe(
            value_ms=latency_ms,
            trace_id=trace_id,
            span_id=span_id,
            is_error=is_error,
            labels=labels
        )

    def export_service_metrics(self, service: str) -> str:
        sections = [
            hist.render_openmetrics(service)
            for (svc, _), hist in self._histograms.items()
            if svc == service
        ]
        return "\n\n".join(sections) + "\n# EOF"

if __name__ == "__main__":
    print("--- MLOps Observability: Metrics & Trace Exemplar Linker Engine ---\n")

    registry = MetricsExemplarRegistry()
    service_name = "triton_reranker_prod"
    metric = "ml_inference_duration_ms"
    registry.register_histogram(service_name, metric, buckets_ms=[10.0, 25.0, 50.0, 100.0, 250.0])

    samples = [
        (8.4, "a1b2c3d4000000000000000000000001", "1111111111111101", False, {"model": "v2.1"}),
        (19.2, "a1b2c3d4000000000000000000000002", "1111111111111102", False, {"model": "v2.1"}),
        (22.7, "a1b2c3d4000000000000000000000003", "1111111111111103", False, {"model": "v2.1"}),
        (41.5, "a1b2c3d4000000000000000000000004", "1111111111111104", False, {"model": "v2.1"}),
        (87.3, "a1b2c3d4000000000000000000000005", "1111111111111105", False, {"model": "v2.1"}),
        (184.6, "deadbeef000000000000000000000006", "2222222222222206", True, {"model": "v2.1"}),
        (312.9, "cafebabe000000000000000000000007", "3333333333333307", True, {"model": "v2.1"}),
    ]

    print("Step 1: Recording 7 inference observations with linked trace exemplars:")
    for lat, tid, sid, err, lbls in samples:
        registry.record_inference(service_name, metric, lat, tid, sid, is_error=err, labels=lbls)

    print("\nOpenMetrics Export (with clickable trace_id exemplar comments):")
    print(registry.export_service_metrics(service_name))
    print("\nStructured Exemplar Correlation Summary:")
    print(json.dumps(registry._histograms[(service_name, metric)].summary(), indent=2))