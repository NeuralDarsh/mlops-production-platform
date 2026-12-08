# MLOps Production Observability & SRE: Streaming tail quantiles (p95/p99) and multi-window error-budget alerts

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class Centroid:
    """Represents a weighted cluster centroid in a 1D T-Digest summary."""
    mean: float
    weight: float

    def add(self, value: float, weight: float = 1.0):
        total_w = self.weight + weight
        self.mean = (self.mean * self.weight + value * weight) / total_w
        self.weight = total_w

class TDigestEstimator:
    """
    Bounded-memory streaming quantile estimator using scale-bounded merging centroids.
    Maintains high resolution near extreme tails (p95, p99, p99.9).
    """
    def __init__(self, compression: float = 50.0):
        if compression < 10.0:
            raise ValueError("compression parameter must be >= 10.0.")
        self.compression = compression
        self.centroids: List[Centroid] = []
        self.total_weight = 0.0
        self.min_val = float("inf")
        self.max_val = float("-inf")
        self._buffer: List[float] = []
        self._buffer_capacity = int(compression * 5)

    def _scale_k(self, q: float) -> float:
        """Arcsin scale function concentrating centroid resolution near q=0 and q=1."""
        q_clamped = max(0.0, min(1.0, q))
        return (self.compression / (2.0 * math.pi)) * math.asin(2.0 * q_clamped - 1.0)

    def add(self, value: float):
        """Ingests a single latency observation into the streaming buffer."""
        val = float(value)
        if val < self.min_val:
            self.min_val = val
        if val > self.max_val:
            self.max_val = val
        self._buffer.append(val)
        if len(self._buffer) >= self._buffer_capacity:
            self.compress()

    def compress(self):
        """Merges buffered observations with existing centroids under scale-function capacity bounds."""
        if not self._buffer and len(self.centroids) <= self.compression:
            return

        candidates = list(self.centroids) + [Centroid(v, 1.0) for v in self._buffer]
        self._buffer.clear()
        candidates.sort(key=lambda c: c.mean)

        total_w = sum(c.weight for c in candidates)
        if total_w == 0:
            return

        merged: List[Centroid] = [candidates[0]]
        weight_so_far = 0.0
        k_limit = self._scale_k(0.0) + 1.0

        for cand in candidates[1:]:
            proposed_weight = merged[-1].weight + cand.weight
            q_next = (weight_so_far + proposed_weight) / total_w
            if self._scale_k(q_next) <= k_limit:
                merged[-1].add(cand.mean, cand.weight)
            else:
                weight_so_far += merged[-1].weight
                k_limit = self._scale_k(weight_so_far / total_w) + 1.0
                merged.append(cand)

        self.centroids = merged
        self.total_weight = total_w

    def quantile(self, q: float) -> float:
        """Estimates value at target quantile q in [0.0, 1.0] via piecewise centroid interpolation."""
        if not (0.0 <= q <= 1.0):
            raise ValueError("Quantile q must be between 0.0 and 1.0.")
        self.compress()
        if not self.centroids:
            return 0.0
        if q == 0.0:
            return self.min_val
        if q == 1.0:
            return self.max_val

        target_rank = q * self.total_weight
        cumulative = 0.0

        for idx, c in enumerate(self.centroids):
            half_w = c.weight / 2.0
            mid_rank = cumulative + half_w

            if target_rank <= mid_rank:
                if idx == 0:
                    span = max(1e-9, mid_rank)
                    return self.min_val + (c.mean - self.min_val) * (target_rank / span)
                prev_c = self.centroids[idx - 1]
                prev_mid = cumulative - (prev_c.weight / 2.0)
                frac = (target_rank - prev_mid) / max(1e-9, mid_rank - prev_mid)
                return prev_c.mean + frac * (c.mean - prev_c.mean)

            cumulative += c.weight

        last_c = self.centroids[-1]
        last_mid = self.total_weight - (last_c.weight / 2.0)
        frac = (target_rank - last_mid) / max(1e-9, self.total_weight - last_mid)
        return last_c.mean + frac * (self.max_val - last_c.mean)

class MultiWindowSLOBurnMonitor:
    """
    Evaluates MLOps inference SLO compliance across paired short/long telemetry windows
    using Google SRE multi-burn-rate alerting rules.
    """
    def __init__(self, service_name: str, slo_target: float = 0.999, latency_slo_ms: float = 100.0):
        if not (0.0 < slo_target < 1.0):
            raise ValueError("slo_target must be strictly between 0.0 and 1.0.")
        self.service_name = service_name
        self.slo_target = slo_target
        self.error_budget = 1.0 - slo_target
        self.latency_slo_ms = latency_slo_ms

        self.tdigest = TDigestEstimator(compression=40.0)
        self.total_events = 0
        self.bad_events = 0

    def record_telemetry(self, latency_ms: float, is_http_error: bool = False):
        """Ingests request latency and error status into T-Digest and SLO counters."""
        self.tdigest.add(latency_ms)
        self.total_events += 1
        if is_http_error or latency_ms > self.latency_slo_ms:
            self.bad_events += 1

    def evaluate_burn_rates(
        self,
        short_window_bad_rate: float,
        long_window_bad_rate: float,
        fast_burn_threshold: float = 14.4,
        slow_burn_threshold: float = 6.0
    ) -> Dict[str, Any]:
        """
        Computes burn rates across short (e.g. 5m) and long (e.g. 1h) windows
        and determines whether a multi-window SLO page should fire.
        """
        short_burn = short_window_bad_rate / self.error_budget
        long_burn = long_window_bad_rate / self.error_budget

        fast_page = (short_burn >= fast_burn_threshold) and (long_burn >= fast_burn_threshold)
        slow_ticket = (short_burn >= slow_burn_threshold) and (long_burn >= slow_burn_threshold)

        severity = "OK"
        if fast_page:
            severity = "PAGE_CRITICAL_FAST_BURN"
        elif slow_ticket:
            severity = "TICKET_WARNING_SLOW_BURN"

        return {
            "service": self.service_name,
            "slo_target_pct": round(self.slo_target * 100.0, 3),
            "error_budget_pct": round(self.error_budget * 100.0, 3),
            "short_window_burn_rate": round(short_burn, 2),
            "long_window_burn_rate": round(long_burn, 2),
            "alert_status": severity,
            "tail_latency_quantiles_ms": {
                "p50": round(self.tdigest.quantile(0.50), 2),
                "p95": round(self.tdigest.quantile(0.95), 2),
                "p99": round(self.tdigest.quantile(0.99), 2),
                "max": round(self.tdigest.max_val, 2)
            },
            "compressed_centroids_count": len(self.tdigest.centroids)
        }

if __name__ == "__main__":
    print("--- MLOps SRE Observability: T-Digest & Multi-Window SLO Burn Monitor ---\n")

    monitor = MultiWindowSLOBurnMonitor(
        service_name="llm_reranker_inference_prod",
        slo_target=0.999,    
        latency_slo_ms=100.0
    )

    print("Step 1: Streaming 1,000 inference latency events through bounded T-Digest:")
    for i in range(1, 1001):
        if i % 50 == 0:
            lat = 140.0 + (i % 120)
        else:
            lat = 18.0 + (i % 18)
        monitor.record_telemetry(latency_ms=lat, is_http_error=False)

    print("\nStep 2: Evaluating transient blip (Short window elevated, Long window healthy):")
    transient_report = monitor.evaluate_burn_rates(
        short_window_bad_rate=0.020, 
        long_window_bad_rate=0.002    
    )
    print(f"Alert Decision: {transient_report['alert_status']} (Short={transient_report['short_window_burn_rate']}x, Long={transient_report['long_window_burn_rate']}x)")

    print("\nStep 3: Evaluating sustained tail-latency SLO violation (Both windows >= 14.4x):")
    critical_report = monitor.evaluate_burn_rates(
        short_window_bad_rate=0.020,  
        long_window_bad_rate=0.018    
    )
    print(json.dumps(critical_report, indent=2))