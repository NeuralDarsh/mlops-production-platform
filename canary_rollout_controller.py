# MLOps Progressive Delivery: Deterministic user hashing, stepwise traffic shifting, and auto-rollback guardrails

import hashlib
import json
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

class RolloutState(Enum):
    IN_PROGRESS = "IN_PROGRESS"
    PROMOTED = "PROMOTED"
    ROLLED_BACK = "ROLLED_BACK"
class VariantMetrics:
    """Tracks live request volume, error count, and cumulative latency per model variant."""
    def __init__(self):
        self.requests = 0
        self.errors = 0
        self.total_latency_ms = 0.0

    def record(self, latency_ms: float, is_error: bool):
        self.requests += 1
        self.total_latency_ms += latency_ms
        if is_error:
            self.errors += 1

    def error_rate(self) -> float:
        return (self.errors / self.requests) if self.requests > 0 else 0.0

    def avg_latency_ms(self) -> float:
        return (self.total_latency_ms / self.requests) if self.requests > 0 else 0.0

    def summary(self) -> Dict[str, Any]:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "error_rate_pct": round(self.error_rate() * 100.0, 2),
            "avg_latency_ms": round(self.avg_latency_ms(), 2)
        }
class CanaryRolloutController:
    """
    Manages progressive canary traffic shifting between a stable Champion model
    and a candidate Canary model with sticky user routing and automated rollback.
    """
    def __init__(
        self,
        champion_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        canary_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        stages: Optional[List[int]] = None,
        max_error_rate: float = 0.05,
        max_latency_ms: float = 100.0,
        min_samples_per_stage: int = 10
    ):
        self.champion_fn = champion_fn
        self.canary_fn = canary_fn
        self.stages = stages or [10, 25, 50, 100]
        self.max_error_rate = max_error_rate
        self.max_latency_ms = max_latency_ms
        self.min_samples_per_stage = min_samples_per_stage

        self.current_stage_idx = 0
        self.canary_weight_pct = self.stages[0]
        self.state = RolloutState.IN_PROGRESS
        self.rollback_reason: Optional[str] = None

        self.champion_metrics = VariantMetrics()
        self.canary_metrics = VariantMetrics()
        self.stage_canary_requests = 0
        self.audit_log: List[Dict[str, Any]] = []

    def _compute_sticky_bucket(self, entity_id: str) -> float:
        """Maps an entity/user ID deterministically into [0.0, 100.0) for sticky routing."""
        digest = hashlib.sha256(entity_id.encode("utf-8")).hexdigest()
        bucket_int = int(digest[:8], 16) % 10000
        return bucket_int / 100.0

    def route_request(self, entity_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Routes request to Champion or Canary based on sticky bucket and current weight."""
        bucket = self._compute_sticky_bucket(entity_id)
        use_canary = (self.state != RolloutState.ROLLED_BACK) and (bucket < self.canary_weight_pct)
        t0 = time.time()
        if use_canary:
            try:
                result = self.canary_fn(payload)
                latency_ms = round((time.time() - t0) * 1000.0, 2)
                self.canary_metrics.record(latency_ms, is_error=False)
                self.stage_canary_requests += 1
                self._evaluate_health_and_progression()
                return {"variant": "canary", "sticky_bucket": bucket, "latency_ms": latency_ms, **result}
            except Exception as exc:
                latency_ms = round((time.time() - t0) * 1000.0, 2)
                self.canary_metrics.record(latency_ms, is_error=True)
                self.stage_canary_requests += 1
                self._evaluate_health_and_progression()
                fallback_res = self.champion_fn(payload)
                return {
                    "variant": "champion_fallback",
                    "canary_error": str(exc),
                    "sticky_bucket": bucket,
                    **fallback_res
                }
        else:
            result = self.champion_fn(payload)
            latency_ms = round((time.time() - t0) * 1000.0, 2)
            self.champion_metrics.record(latency_ms, is_error=False)
            return {"variant": "champion", "sticky_bucket": bucket, "latency_ms": latency_ms, **result}
    def _trigger_rollback(self, reason: str):
        """Immediately halts rollout and reverts 100% of traffic back to Champion."""
        self.state = RolloutState.ROLLED_BACK
        self.canary_weight_pct = 0
        self.rollback_reason = reason
        self.audit_log.append({
            "event": "AUTO_ROLLBACK",
            "reason": reason,
            "timestamp": time.time()
        })
        print(f"[AUTO-ROLLBACK TRIGGERED] Traffic snapped to 0% Canary! Reason: {reason}")

    def _evaluate_health_and_progression(self):
        """Checks SLO guardrails and promotes to next traffic stage once sample quota passes."""
        if self.state != RolloutState.IN_PROGRESS:
            return

        if self.canary_metrics.requests >= 3:
            err_rate = self.canary_metrics.error_rate()
            avg_lat = self.canary_metrics.avg_latency_ms()
            if err_rate > self.max_error_rate:
                self._trigger_rollback(
                    f"Canary error rate {err_rate * 100:.1f}% exceeded max threshold {self.max_error_rate * 100:.1f}%"
                )
                return
            if avg_lat > self.max_latency_ms:
                self._trigger_rollback(
                    f"Canary latency {avg_lat:.1f}ms exceeded max threshold {self.max_latency_ms:.1f}ms"
                )
                return
        if self.stage_canary_requests >= self.min_samples_per_stage:
            if self.current_stage_idx + 1 < len(self.stages):
                prev_weight = self.canary_weight_pct
                self.current_stage_idx += 1
                self.canary_weight_pct = self.stages[self.current_stage_idx]
                self.stage_canary_requests = 0
                self.audit_log.append({
                    "event": "STAGE_PROMOTED",
                    "from_pct": prev_weight,
                    "to_pct": self.canary_weight_pct
                })
                print(
                    f"[STAGE PROMOTED] Canary health verified -> Increasing traffic weight: "
                    f"{prev_weight}% -> {self.canary_weight_pct}%"
                )
            else:
                self.state = RolloutState.PROMOTED
                self.audit_log.append({"event": "FULL_PROMOTION_COMPLETE", "weight_pct": 100})
                print("[ROLLOUT COMPLETE] Canary model promoted to 100% Production!")

    def get_status_report(self) -> Dict[str, Any]:
        return {
            "rollout_state": self.state.value,
            "active_canary_weight_pct": self.canary_weight_pct,
            "rollback_reason": self.rollback_reason,
            "champion_metrics": self.champion_metrics.summary(),
            "canary_metrics": self.canary_metrics.summary(),
            "audit_log": self.audit_log
        }
if __name__ == "__main__":
    print("--- MLOps Progressive Delivery: Canary Rollout Controller ---\n")

    def stable_champion(payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"score": 0.88, "model": "v1.0_champion"}
    print("Scenario 1: Healthy Canary progression across stages [20%, 50%, 100%]:")

    def healthy_canary(payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"score": 0.92, "model": "v2.0_canary"}

    healthy_controller = CanaryRolloutController(
        champion_fn=stable_champion,
        canary_fn=healthy_canary,
        stages=[20, 50, 100],
        min_samples_per_stage=5
    )
    for i in range(40):
        healthy_controller.route_request(f"user_id_{i}", {"feature_x": i})

    print(f"  Final Healthy Rollout State: {healthy_controller.state.value} ({healthy_controller.canary_weight_pct}% traffic)\n")
    print("Scenario 2: Degraded Canary experiencing 40% error rate -> Auto-Rollback:")

    def buggy_canary(payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("feature_x", 0) % 2 == 0:
            raise RuntimeError("Tensor shape mismatch in v2.1_canary")
        return {"score": 0.91, "model": "v2.1_canary"}

    rollback_controller = CanaryRolloutController(
        champion_fn=stable_champion,
        canary_fn=buggy_canary,
        stages=[25, 50, 100],
        max_error_rate=0.10,
        min_samples_per_stage=5
    )
    for i in range(25):
        rollback_controller.route_request(f"user_id_{i}", {"feature_x": i})

    print("\nRollback Scenario Audit Report:")
    print(json.dumps(rollback_controller.get_status_report(), indent=2))