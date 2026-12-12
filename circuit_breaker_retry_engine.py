# MLOps Fault Tolerance & Resilience: CLOSED/OPEN/HALF_OPEN state machine, full-jitter backoff, and fallbacks

import json
import random
import threading
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

class CircuitState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitOpenError(RuntimeError):
    """Raised immediately when calls are rejected by an OPEN circuit breaker."""

class CircuitBreakerRetryEngine:
    """
    Protects downstream MLOps dependencies (feature stores, vector DBs, model endpoints)
    using a three-state circuit breaker paired with full-jitter exponential backoff retries.
    """
    def __init__(
        self,
        service_name: str,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 0.25,
        half_open_success_target: int = 2,
        max_retries: int = 2,
        base_backoff_sec: float = 0.02,
        max_backoff_sec: float = 0.20
    ):
        if failure_threshold <= 0 or half_open_success_target <= 0:
            raise ValueError("Thresholds must be strictly positive.")
        self.service_name = service_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_sec = recovery_timeout_sec
        self.half_open_success_target = half_open_success_target
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec

        self.state = CircuitState.CLOSED
        self.consecutive_failures = 0
        self.half_open_successes = 0
        self.opened_at: Optional[float] = None
        self._lock = threading.Lock()

        self.total_calls = 0
        self.fast_fail_rejections = 0
        self.fallback_invocations = 0
        self.state_transitions: List[Dict[str, Any]] = []

    def _transition_to(self, new_state: CircuitState, reason: str):
        if self.state != new_state:
            old_state = self.state
            self.state = new_state
            self.state_transitions.append({
                "from": old_state.value,
                "to": new_state.value,
                "reason": reason
            })
            print(f"[CIRCUIT {self.service_name}] {old_state.value} -> {new_state.value} ({reason})")

    def _compute_full_jitter_delay(self, attempt: int) -> float:
        """Computes full-jitter exponential backoff: random_uniform(0, min(cap, base * 2^attempt))."""
        ceiling = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** attempt))
        return random.uniform(0.0, ceiling)

    def _before_call(self, now: float):
        with self._lock:
            self.total_calls += 1
            if self.state == CircuitState.OPEN:
                elapsed = now - (self.opened_at or now)
                if elapsed >= self.recovery_timeout_sec:
                    self.half_open_successes = 0
                    self._transition_to(
                        CircuitState.HALF_OPEN,
                        f"Recovery timeout ({self.recovery_timeout_sec}s) elapsed; admitting probe"
                    )
                else:
                    self.fast_fail_rejections += 1
                    raise CircuitOpenError(
                        f"Circuit '{self.service_name}' is OPEN (retry in {self.recovery_timeout_sec - elapsed:.3f}s)"
                    )

    def _record_success(self):
        with self._lock:
            self.consecutive_failures = 0
            if self.state == CircuitState.HALF_OPEN:
                self.half_open_successes += 1
                if self.half_open_successes >= self.half_open_success_target:
                    self._transition_to(
                        CircuitState.CLOSED,
                        f"{self.half_open_successes} consecutive HALF_OPEN probes succeeded"
                    )
                    self.opened_at = None

    def _record_failure(self, now: float, err_msg: str):
        with self._lock:
            self.consecutive_failures += 1
            if self.state == CircuitState.HALF_OPEN:
                self.opened_at = now
                self._transition_to(CircuitState.OPEN, f"HALF_OPEN probe failed: {err_msg}")
            elif self.state == CircuitState.CLOSED and self.consecutive_failures >= self.failure_threshold:
                self.opened_at = now
                self._transition_to(
                    CircuitState.OPEN,
                    f"Reached {self.consecutive_failures} consecutive failures ({err_msg})"
                )

    def execute(
        self,
        fn: Callable[..., Any],
        *args: Any,
        fallback_fn: Optional[Callable[..., Any]] = None,
        **kwargs: Any
    ) -> Any:
        """
        Executes target callable guarded by circuit state and full-jitter retries.
        Invokes fallback_fn cleanly if the circuit is OPEN or retries are exhausted.
        """
        try:
            self._before_call(time.time())
        except CircuitOpenError:
            if fallback_fn is not None:
                self.fallback_invocations += 1
                return fallback_fn(*args, **kwargs)
            raise

        allowed_attempts = 1 if self.state == CircuitState.HALF_OPEN else (1 + self.max_retries)
        last_exc: Optional[Exception] = None

        for attempt in range(allowed_attempts):
            try:
                result = fn(*args, **kwargs)
                self._record_success()
                return result
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < allowed_attempts:
                    delay = self._compute_full_jitter_delay(attempt)
                    time.sleep(delay)

        self._record_failure(time.time(), str(last_exc))

        if fallback_fn is not None:
            self.fallback_invocations += 1
            return fallback_fn(*args, **kwargs)
        raise last_exc

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "service_name": self.service_name,
            "current_state": self.state.value,
            "total_calls": self.total_calls,
            "fast_fail_rejections": self.fast_fail_rejections,
            "fallback_invocations": self.fallback_invocations,
            "state_transitions": self.state_transitions
        }

if __name__ == "__main__":
    print("--- MLOps Resilience: Three-State Circuit Breaker & Jitter Retry Engine ---\n")
    random.seed(42)

    downstream_healthy = True

    def fetch_realtime_user_features(user_id: str) -> Dict[str, Any]:
        if not downstream_healthy:
            raise ConnectionError("Redis Feature Store timeout (503)")
        return {"user_id": user_id, "source": "realtime_redis", "affinity_score": 0.91}

    def cached_feature_fallback(user_id: str) -> Dict[str, Any]:
        return {"user_id": user_id, "source": "local_stale_cache_fallback", "affinity_score": 0.50}

    breaker = CircuitBreakerRetryEngine(
        service_name="redis_feature_store",
        failure_threshold=2,
        recovery_timeout_sec=0.15,
        half_open_success_target=2,
        max_retries=1,
        base_backoff_sec=0.01
    )

    print("Step 1: Normal operation (Circuit CLOSED):")
    print(" ", breaker.execute(fetch_realtime_user_features, "u_101", fallback_fn=cached_feature_fallback))

    print("\nStep 2: Simulating downstream outage (Trips CLOSED -> OPEN):")
    downstream_healthy = False
    for uid in ["u_102", "u_103", "u_104", "u_105"]:
        res = breaker.execute(fetch_realtime_user_features, uid, fallback_fn=cached_feature_fallback)
        print(f"Request {uid} -> State: {breaker.state.value} | Result: {res['source']}")

    print("\nStep 3: Waiting for recovery cooldown & restoring downstream (HALF_OPEN -> CLOSED):")
    time.sleep(0.18)
    downstream_healthy = True

    for uid in ["u_106", "u_107", "u_108"]:
        res = breaker.execute(fetch_realtime_user_features, uid, fallback_fn=cached_feature_fallback)
        print(f"Request {uid} -> State: {breaker.state.value} | Result: {res['source']}")

    print("\nCircuit Breaker Resilience & Transition Audit:")
    print(json.dumps(breaker.get_diagnostics(), indent=2))