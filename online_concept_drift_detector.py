# MLOps Streaming Observability: Sequential change-point detection, Hoeffding adaptive windowing, and window pruning

import json
import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

class PageHinkleyDetector:
    """
    Sequential change-point detector monitoring cumulative error/metric deviations
    from the running mean to flag sustained upward concept drift.
    """
    def __init__(self, delta: float = 0.005, lambda_threshold: float = 15.0, min_instances: int = 20):
        self.delta = delta
        self.lambda_threshold = lambda_threshold
        self.min_instances = min_instances
        self.reset()

    def reset(self):
        self.n = 0
        self.running_mean = 0.0
        self.cumulative_sum = 0.0
        self.min_cumulative_sum = 0.0

    def update(self, value: float) -> Tuple[bool, float]:
        """
        Ingests one streaming observation (e.g., prediction error 0/1 or loss).
        Returns: (drift_detected: bool, ph_statistic: float)
        """
        self.n += 1
        self.running_mean += (value - self.running_mean) / self.n
        self.cumulative_sum += (value - self.running_mean - self.delta)

        if self.cumulative_sum < self.min_cumulative_sum:
            self.min_cumulative_sum = self.cumulative_sum

        ph_stat = self.cumulative_sum - self.min_cumulative_sum
        if self.n >= self.min_instances and ph_stat > self.lambda_threshold:
            return True, round(ph_stat, 4)

        return False, round(ph_stat, 4)
class ADWINWindowDetector:
    """
    Adaptive Windowing (ADWIN) detector that dynamically grows during stationary regimes
    and drops outdated sub-windows whenever a statistically significant mean shift occurs.
    """
    def __init__(self, confidence_delta: float = 0.01, max_window_size: int = 500, min_subwindow: int = 10):
        if not (0.0 < confidence_delta < 1.0):
            raise ValueError("confidence_delta must be strictly between 0.0 and 1.0.")
        self.confidence_delta = confidence_delta
        self.max_window_size = max_window_size
        self.min_subwindow = min_subwindow
        self.window: Deque[float] = deque()

    def _compute_hoeffding_bound(self, n0: int, n1: int) -> float:
        """Computes Hoeffding-derived cut threshold epsilon_cut for two sub-windows."""
        n_total = n0 + n1
        harmonic_m = 1.0 / ((1.0 / n0) + (1.0 / n1))
        delta_prime = self.confidence_delta / math.log(max(2, n_total))
        return math.sqrt((1.0 / (2.0 * harmonic_m)) * math.log(4.0 / delta_prime))

    def update(self, value: float) -> Tuple[bool, Dict[str, Any]]:
        """
        Appends observation to adaptive window and checks all valid split points.
        Drops stale prefix W0 if |mean(W0) - mean(W1)| >= epsilon_cut.
        """
        self.window.append(float(value))
        if len(self.window) > self.max_window_size:
            self.window.popleft()

        n = len(self.window)
        if n < 2 * self.min_subwindow:
            return False, {"window_size": n, "drift_detected": False}

        items = list(self.window)
        total_sum = sum(items)
        prefix_sum = sum(items[: self.min_subwindow - 1])

        drift_triggered = False
        best_delta_mean = 0.0
        cut_index = 0

        for split_idx in range(self.min_subwindow, n - self.min_subwindow + 1):
            prefix_sum += items[split_idx - 1]
            suffix_sum = total_sum - prefix_sum

            n0 = split_idx
            n1 = n - split_idx
            mean_0 = prefix_sum / n0
            mean_1 = suffix_sum / n1
            diff = abs(mean_0 - mean_1)
            eps_cut = self._compute_hoeffding_bound(n0, n1)

            if diff >= eps_cut and diff > best_delta_mean:
                drift_triggered = True
                best_delta_mean = diff
                cut_index = split_idx

        if drift_triggered:
            for _ in range(cut_index):
                self.window.popleft()

            return True, {
                "drift_detected": True,
                "pruned_stale_samples": cut_index,
                "new_window_size": len(self.window),
                "mean_shift_magnitude": round(best_delta_mean, 4)
            }

        return False, {"window_size": len(self.window), "drift_detected": False}
if __name__ == "__main__":
    print("--- MLOps Streaming Observability: ADWIN & Page-Hinkley Concept Drift Engine ---\n")

    ph_detector = PageHinkleyDetector(delta=0.01, lambda_threshold=8.0, min_instances=15)
    adwin_detector = ADWINWindowDetector(confidence_delta=0.05, max_window_size=300, min_subwindow=10)
    stream_errors = (
        [1.0 if (i % 10 == 0) else 0.0 for i in range(100)]
        + [1.0 if (i % 3 != 0) else 0.0 for i in range(60)]
    )

    print("Streaming 160 live prediction error observations (Concept shift injected at t=100):")
    ph_alerts: List[Dict[str, Any]] = []
    adwin_alerts: List[Dict[str, Any]] = []

    for step, err in enumerate(stream_errors, start=1):
        ph_triggered, ph_stat = ph_detector.update(err)
        if ph_triggered:
            ph_alerts.append({"step": step, "ph_statistic": ph_stat})
            print(f"[PAGE-HINKLEY ALERT] Drift detected at step t={step} (PH Stat={ph_stat}) -> Resetting accumulator.")
            ph_detector.reset()

        adwin_triggered, adwin_meta = adwin_detector.update(err)
        if adwin_triggered:
            adwin_alerts.append({"step": step, **adwin_meta})
            print(
                f"[ADWIN WINDOW CUT] Drift detected at step t={step} | "
                f"Pruned {adwin_meta['pruned_stale_samples']} stale points -> New Window: {adwin_meta['new_window_size']} "
                f"(Shift Δ={adwin_meta['mean_shift_magnitude']})"
            )

    print("\nConcept Drift Detection Summary Report:")
    print(json.dumps({
        "total_stream_events": len(stream_errors),
        "concept_shift_injection_step": 101,
        "page_hinkley_alerts": ph_alerts,
        "adwin_window_cuts": adwin_alerts,
        "final_adwin_active_window": len(adwin_detector.window)
    }, indent=2))