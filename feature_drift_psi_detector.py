# MLOps Observability & Continuous Training: Quantile baseline binning, PSI divergence scoring, and retraining alerts

import bisect
import json
import math
from enum import Enum
from typing import Any, Dict, List, Optional

class DriftSeverity(Enum):
    HEALTHY = "NO_SIGNIFICANT_DRIFT"
    MODERATE_WARNING = "MODERATE_DRIFT_WARNING"
    SEVERE_ALERT = "SEVERE_DRIFT_RETRAIN_TRIGGERED"

class FeatureBaselineProfile:
    """Stores quantile bin edges and expected proportions derived from training data."""
    def __init__(self, feature_name: str, bin_edges: List[float], expected_proportions: List[float]):
        self.feature_name = feature_name
        self.bin_edges = bin_edges
        self.expected_proportions = expected_proportions

class FeatureDriftPSIDetector:
    """
    Monitors live production feature distributions against training baselines using
    the Population Stability Index (PSI) to trigger automated retraining alerts.
    """
    def __init__(
        self,
        num_bins: int = 10,
        warning_threshold: float = 0.10,
        critical_threshold: float = 0.25,
        epsilon: float = 1e-6
    ):
        if num_bins < 2:
            raise ValueError("num_bins must be at least 2.")
        self.num_bins = num_bins
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.epsilon = epsilon
        self.baselines: Dict[str, FeatureBaselineProfile] = {}

    def fit_baseline(self, feature_name: str, reference_values: List[float]):
        """Computes quantile bin boundaries and reference density proportions from training data."""
        if len(reference_values) < self.num_bins:
            raise ValueError(f"Need at least {self.num_bins} samples to fit '{feature_name}' baseline.")

        sorted_vals = sorted(reference_values)
        n = len(sorted_vals)
        edges: List[float] = []
        for b in range(1, self.num_bins):
            idx = int(round((b / self.num_bins) * n)) - 1
            idx = max(0, min(n - 1, idx))
            edges.append(sorted_vals[idx])
        unique_edges = sorted(list(set(edges)))
        proportions = self._compute_bin_proportions(sorted_vals, unique_edges)

        self.baselines[feature_name] = FeatureBaselineProfile(
            feature_name=feature_name,
            bin_edges=unique_edges,
            expected_proportions=proportions
        )
        print(f"[BASELINE FITTED] '{feature_name}' profiled across {len(proportions)} quantile buckets.")

    def _compute_bin_proportions(self, values: List[float], bin_edges: List[float]) -> List[float]:
        """Assigns values to histogram buckets and normalizes counts into proportions."""
        bucket_count = len(bin_edges) + 1
        counts = [0] * bucket_count
        total = len(values)
        for v in values:
            idx = bisect.bisect_right(bin_edges, v)
            counts[idx] += 1

        return [max(self.epsilon, c / total) for c in counts]

    def evaluate_feature_drift(self, feature_name: str, live_values: List[float]) -> Dict[str, Any]:
        """Computes PSI score between baseline and live production sample window."""
        if feature_name not in self.baselines:
            raise KeyError(f"Feature '{feature_name}' has no fitted baseline profile.")
        if not live_values:
            raise ValueError("live_values must not be empty.")
        profile = self.baselines[feature_name]
        actual_props = self._compute_bin_proportions(live_values, profile.bin_edges)
        psi_total = 0.0
        bucket_breakdown = []
        for idx, (e_prop, a_prop) in enumerate(zip(profile.expected_proportions, actual_props)):
            bucket_psi = (a_prop - e_prop) * math.log(a_prop / e_prop)
            psi_total += bucket_psi
            bucket_breakdown.append({
                "bucket": idx,
                "expected_pct": round(e_prop * 100.0, 2),
                "actual_pct": round(a_prop * 100.0, 2),
                "bucket_psi": round(bucket_psi, 5)
            })
        psi_rounded = round(psi_total, 4)
        if psi_rounded >= self.critical_threshold:
            severity = DriftSeverity.SEVERE_ALERT
        elif psi_rounded >= self.warning_threshold:
            severity = DriftSeverity.MODERATE_WARNING
        else:
            severity = DriftSeverity.HEALTHY

        return {
            "feature_name": feature_name,
            "sample_size": len(live_values),
            "psi_score": psi_rounded,
            "severity": severity.value,
            "retrain_required": severity == DriftSeverity.SEVERE_ALERT,
            "bucket_breakdown": bucket_breakdown
        }
    def audit_batch_features(self, live_feature_batch: Dict[str, List[float]]) -> Dict[str, Any]:
        """Audits multiple model input features simultaneously and emits an overall CT trigger verdict."""
        feature_reports = {}
        drifted_features = []
        for fname, values in live_feature_batch.items():
            if fname in self.baselines:
                rep = self.evaluate_feature_drift(fname, values)
                feature_reports[fname] = {
                    "psi_score": rep["psi_score"],
                    "severity": rep["severity"],
                    "retrain_required": rep["retrain_required"]
                }
                if rep["retrain_required"]:
                    drifted_features.append(fname)

        return {
            "overall_ct_retrain_triggered": len(drifted_features) > 0,
            "critical_drifted_features": drifted_features,
            "feature_summaries": feature_reports
        }
if __name__ == "__main__":
    print("--- MLOps Observability: PSI Feature Drift Detection Engine ---\n")

    detector = FeatureDriftPSIDetector(num_bins=5, warning_threshold=0.10, critical_threshold=0.25)

    print("Step 1: Fitting training distribution baselines:")
    train_transaction_amount = [10.0 + (i % 90) for i in range(500)]      
    train_session_duration = [30.0 + (i % 120) for i in range(500)]       

    detector.fit_baseline("transaction_amount_usd", train_transaction_amount)
    detector.fit_baseline("session_duration_sec", train_session_duration)
    print("\nStep 2: Auditing healthy production traffic window:")
    live_healthy_batch = {
        "transaction_amount_usd": [11.0 + (i % 89) for i in range(300)],
        "session_duration_sec": [31.0 + (i % 118) for i in range(300)]
    }
    healthy_audit = detector.audit_batch_features(live_healthy_batch)
    print(json.dumps(healthy_audit, indent=2))
    print("\nStep 3: Auditing drifted production window (Severe shift on 'transaction_amount_usd'):")
    live_drifted_batch = {
        "transaction_amount_usd": [65.0 + (i % 85) for i in range(300)], 
        "session_duration_sec": [32.0 + (i % 119) for i in range(300)]     
    }
    drifted_audit = detector.audit_batch_features(live_drifted_batch)
    print(json.dumps(drifted_audit, indent=2))