# MLOps Continuous Profiling & Performance Debugging: Folded stacks, self/total attribution, and diff hotspots

import json
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

class FlameGraphStackAggregator:
    """
    Aggregates sampled call stacks into folded flame-graph counts, computes
    inclusive (total) vs. exclusive (self) frame shares, and compares baseline
    vs. live profiles to highlight CPU regressions.
    """
    def __init__(self, sample_interval_ms: float = 10.0):
        if sample_interval_ms <= 0:
            raise ValueError("sample_interval_ms must be strictly positive.")
        self.sample_interval_ms = sample_interval_ms
        self.folded_stacks: Counter[str] = Counter()
        self.total_samples = 0

    def ingest_stack_sample(self, frames: List[str], weight: int = 1):
        """
        Records a single call-stack snapshot ordered from root caller -> leaf callee.
        Example: ["api_handler", "preprocess", "regex_tokenize"]
        """
        if not frames or weight <= 0:
            return
        cleaned = [f.strip() for f in frames if f.strip()]
        if not cleaned:
            return
        folded_key = ";".join(cleaned)
        self.folded_stacks[folded_key] += weight
        self.total_samples += weight

    def compute_frame_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Computes inclusive (total) and exclusive (self) sample counts, percentages,
        and estimated CPU time per function frame.
        """
        self_counts: Counter[str] = Counter()
        total_counts: Counter[str] = Counter()
        for stack_str, count in self.folded_stacks.items():
            frames = stack_str.split(";")
            self_counts[frames[-1]] += count
            for frame in set(frames):
                total_counts[frame] += count

        stats: Dict[str, Dict[str, Any]] = {}
        for frame in sorted(total_counts.keys()):
            s_cnt = self_counts.get(frame, 0)
            t_cnt = total_counts[frame]
            s_pct = round((s_cnt / self.total_samples) * 100.0, 2) if self.total_samples else 0.0
            t_pct = round((t_cnt / self.total_samples) * 100.0, 2) if self.total_samples else 0.0
            stats[frame] = {
                "self_samples": s_cnt,
                "self_pct": s_pct,
                "self_est_ms": round(s_cnt * self.sample_interval_ms, 1),
                "total_samples": t_cnt,
                "total_pct": t_pct,
                "total_est_ms": round(t_cnt * self.sample_interval_ms, 1)
            }
        return stats

    def get_top_hotspots(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """Returns the top N functions ranked by exclusive (self) CPU usage."""
        stats = self.compute_frame_stats()
        ranked = sorted(stats.items(), key=lambda item: item[1]["self_pct"], reverse=True)
        return [{"function": name, **metrics} for name, metrics in ranked[:top_n]]

    def export_folded_text(self) -> str:
        """Exports aggregated stacks in standard FlameGraph folded format."""
        lines = [
            f"{stack} {count}"
            for stack, count in sorted(self.folded_stacks.items(), key=lambda item: item[1], reverse=True)
        ]
        return "\n".join(lines)

    @staticmethod
    def diff_profiles(
        baseline: "FlameGraphStackAggregator",
        candidate: "FlameGraphStackAggregator",
        regression_threshold_pct: float = 5.0
    ) -> List[Dict[str, Any]]:
        """
        Compares self-time CPU share between baseline and candidate profiles
        to flag post-deployment performance regressions.
        """
        base_stats = baseline.compute_frame_stats()
        cand_stats = candidate.compute_frame_stats()
        all_funcs = sorted(set(base_stats.keys()) | set(cand_stats.keys()))

        regressions: List[Dict[str, Any]] = []
        for fn in all_funcs:
            b_pct = base_stats.get(fn, {}).get("self_pct", 0.0)
            c_pct = cand_stats.get(fn, {}).get("self_pct", 0.0)
            delta = round(c_pct - b_pct, 2)
            if delta >= regression_threshold_pct:
                regressions.append({
                    "function": fn,
                    "baseline_self_pct": b_pct,
                    "candidate_self_pct": c_pct,
                    "delta_pct_points": delta,
                    "status": "CPU_REGRESSION_ALERT"
                })
        return sorted(regressions, key=lambda r: r["delta_pct_points"], reverse=True)

if __name__ == "__main__":
    print("--- MLOps Continuous Profiling: Flame-Graph Stack Aggregator ---\n")

    baseline_profiler = FlameGraphStackAggregator(sample_interval_ms=10.0)
    baseline_samples = [
        (["serve_request", "validate_schema"], 12),
        (["serve_request", "preprocess", "normalize_tensor"], 25),
        (["serve_request", "preprocess", "tokenize"], 28),
        (["serve_request", "model_forward", "matmul_kernel"], 85),
        (["serve_request", "serialize_json"], 15),
    ]
    for stack, weight in baseline_samples:
        baseline_profiler.ingest_stack_sample(stack, weight=weight)
    candidate_profiler = FlameGraphStackAggregator(sample_interval_ms=10.0)
    candidate_samples = [
        (["serve_request", "validate_schema"], 10),
        (["serve_request", "preprocess", "normalize_tensor"], 22),
        (["serve_request", "preprocess", "tokenize", "slow_regex_split"], 68),
        (["serve_request", "model_forward", "matmul_kernel"], 80),
        (["serve_request", "serialize_json"], 20),
    ]
    for stack, weight in candidate_samples:
        candidate_profiler.ingest_stack_sample(stack, weight=weight)

    print("Step 1: Exported Folded Flame-Graph Format (Candidate v1.1):")
    print(candidate_profiler.export_folded_text())

    print("\nStep 2: Top 4 Exclusive Self-Time CPU Hotspots (Candidate v1.1):")
    print(json.dumps(candidate_profiler.get_top_hotspots(top_n=4), indent=2))

    print("\nStep 3: Differential Profile Regression Check (v1.0 -> v1.1):")
    diffs = FlameGraphStackAggregator.diff_profiles(baseline_profiler, candidate_profiler, regression_threshold_pct=5.0)
    print(json.dumps(diffs, indent=2))