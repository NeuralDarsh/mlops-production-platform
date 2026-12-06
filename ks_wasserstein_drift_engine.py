# MLOps Statistical Observability: Empirical CDF supremum distance, Smirnov p-values, and Earth Mover's Distance

import json
import math
from typing import Any, Dict, List, Tuple

class KSWassersteinDriftEngine:
    """
    Non-parametric continuous distribution drift engine computing two-sample
    Kolmogorov-Smirnov (KS) statistics, asymptotic p-values, and 1D Wasserstein distances.
    """
    def __init__(self, alpha: float = 0.01, max_wasserstein_shift: float = 5.0):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha significance level must be between 0.0 and 1.0.")
        self.alpha = alpha
        self.max_wasserstein_shift = max_wasserstein_shift
        self.reference_distributions: Dict[str, List[float]] = {}

    def register_reference(self, feature_name: str, samples: List[float]):
        """Stores sorted reference samples from training/validation baseline."""
        if len(samples) < 5:
            raise ValueError(f"Reference sample size for '{feature_name}' must be >= 5.")
        self.reference_distributions[feature_name] = sorted(float(x) for x in samples)
        print(f"[REFERENCE REGISTERED] '{feature_name}' ({len(samples)} sorted observations).")

    def _compute_ks_and_wasserstein(
        self, ref_sorted: List[float], live_sorted: List[float]
    ) -> Tuple[float, float]:
        """
        Computes exact two-sample KS supremum D_{n,m} and 1D Wasserstein distance W_1
        via single-pass merge traversal over combined order statistics.
        """
        n = len(ref_sorted)
        m = len(live_sorted)
        all_points = sorted(set(ref_sorted) | set(live_sorted))

        i = 0
        j = 0
        ks_stat = 0.0
        wasserstein_dist = 0.0

        for idx, x in enumerate(all_points):

            while i < n and ref_sorted[i] <= x:
                i += 1
            while j < m and live_sorted[j] <= x:
                j += 1

            cdf_ref = i / n
            cdf_live = j / m
            vertical_diff = abs(cdf_ref - cdf_live)

            if vertical_diff > ks_stat:
                ks_stat = vertical_diff

            if idx + 1 < len(all_points):
                dx = all_points[idx + 1] - x
                wasserstein_dist += vertical_diff * dx

        return ks_stat, wasserstein_dist

    def _approximate_ks_pvalue(self, ks_stat: float, n: int, m: int) -> float:
        """
        Computes asymptotic two-sample Smirnov p-value using the Kolmogorov tail series:
        P(D > d) = 2 * sum_{k=1..inf} (-1)^(k-1) * exp(-2 * k^2 * lambda^2)
        """
        if ks_stat <= 0.0:
            return 1.0
        en = math.sqrt((n * m) / (n + m))
        lam = (en + 0.12 + (0.11 / en)) * ks_stat

        if lam < 0.05:
            return 1.0

        p_val = 0.0
        for k in range(1, 101):
            term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k ** 2) * (lam ** 2))
            p_val += term
            if abs(term) < 1e-12:
                break

        return max(0.0, min(1.0, p_val))

    def test_feature(self, feature_name: str, live_samples: List[float]) -> Dict[str, Any]:
        """Evaluates statistical drift on a live feature batch against its reference."""
        if feature_name not in self.reference_distributions:
            raise KeyError(f"Feature '{feature_name}' has no registered reference distribution.")
        if len(live_samples) < 5:
            raise ValueError("live_samples must contain at least 5 observations.")

        ref_sorted = self.reference_distributions[feature_name]
        live_sorted = sorted(float(x) for x in live_samples)

        ks_stat, w1_dist = self._compute_ks_and_wasserstein(ref_sorted, live_sorted)
        p_value = self._approximate_ks_pvalue(ks_stat, len(ref_sorted), len(live_sorted))
        c_alpha = math.sqrt(-0.5 * math.log(self.alpha / 2.0))
        critical_d = c_alpha * math.sqrt((len(ref_sorted) + len(live_sorted)) / (len(ref_sorted) * len(live_sorted)))

        statistically_significant = (p_value < self.alpha) and (ks_stat > critical_d)
        practically_significant = w1_dist > self.max_wasserstein_shift
        drift_alert = statistically_significant and practically_significant

        return {
            "feature_name": feature_name,
            "ref_samples": len(ref_sorted),
            "live_samples": len(live_sorted),
            "ks_statistic": round(ks_stat, 4),
            "ks_critical_value": round(critical_d, 4),
            "p_value": round(p_value, 6),
            "wasserstein_distance_w1": round(w1_dist, 4),
            "drift_detected": drift_alert,
            "diagnosis": (
                "DRIFT_ALERT_TRIGGERED"
                if drift_alert
                else ("MINOR_VARIANCE_ONLY" if statistically_significant else "STABLE_DISTRIBUTION")
            )
        }
if __name__ == "__main__":
    print("--- MLOps Statistical Observability: KS & Wasserstein-1 Drift Engine ---\n")

    engine = KSWassersteinDriftEngine(alpha=0.01, max_wasserstein_shift=4.0)

    print("Step 1: Registering reference feature baselines:")
    ref_latency_score = [20.0 + (i % 30) for i in range(400)]     
    ref_embedding_norm = [1.0 + (i % 20) * 0.05 for i in range(400)]  

    engine.register_reference("api_response_latency_ms", ref_latency_score)
    engine.register_reference("query_embedding_l2_norm", ref_embedding_norm)

    print("\nStep 2: Testing stable production distribution:")
    live_stable = [20.2 + (i % 30) for i in range(250)]
    res_stable = engine.test_feature("api_response_latency_ms", live_stable)
    print(json.dumps(res_stable, indent=2))
    print("\nStep 3: Testing shifted production distribution (+18ms shift):")
    live_shifted = [38.0 + (i % 30) for i in range(250)]
    res_shifted = engine.test_feature("api_response_latency_ms", live_shifted)
    print(json.dumps(res_shifted, indent=2))