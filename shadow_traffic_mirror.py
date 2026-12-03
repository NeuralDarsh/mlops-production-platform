# MLOps Safe Rollout & Validation: Non-blocking traffic mirroring, fault isolation, and champion-challenger parity

import asyncio
import json
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional

class ShadowTrafficMirror:
    """
    Routes live inference requests synchronously to a Primary (Champion) model
    while asynchronously mirroring cloned payloads to a Shadow (Challenger) model
    for zero-risk parity and latency validation.
    """
    def __init__(
        self,
        primary_model_fn: Callable[[Dict[str, Any]], Coroutine[Any, Any, Dict[str, Any]]],
        shadow_model_fn: Callable[[Dict[str, Any]], Coroutine[Any, Any, Dict[str, Any]]],
        mirror_sample_rate: float = 1.0,
        shadow_timeout_sec: float = 0.25, 
        divergence_threshold: float = 0.05
    ):
        if not (0.0 <= mirror_sample_rate <= 1.0):
            raise ValueError("mirror_sample_rate must be between 0.0 and 1.0.")
        self.primary_model_fn = primary_model_fn
        self.shadow_model_fn = shadow_model_fn
        self.mirror_sample_rate = mirror_sample_rate
        self.shadow_timeout_sec = shadow_timeout_sec
        self.divergence_threshold = divergence_threshold
        self._background_tasks: set[asyncio.Task] = set()
        self.audit_records: List[Dict[str, Any]] = []
        self.total_primary_requests = 0
        self.total_mirrored_requests = 0
        self.shadow_errors = 0

    async def infer(self, request_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Serves the primary prediction immediately and schedules background shadow evaluation.
        """
        self.total_primary_requests += 1
        t0 = time.time()
        primary_output = await self.primary_model_fn(dict(payload))
        primary_latency_ms = round((time.time() - t0) * 1000.0, 2)
        should_mirror = (self.total_primary_requests % max(1, int(round(1.0 / self.mirror_sample_rate)))) == 0 if self.mirror_sample_rate > 0 else False

        if should_mirror:
            self.total_mirrored_requests += 1
            cloned_payload = json.loads(json.dumps(payload)) 
            task = asyncio.create_task(
                self._evaluate_shadow_isolated(request_id, cloned_payload, primary_output, primary_latency_ms)
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        return {
            "request_id": request_id,
            "served_by": "primary_champion",
            "primary_latency_ms": primary_latency_ms,
            **primary_output
        }

    async def _evaluate_shadow_isolated(
        self,
        request_id: str,
        payload: Dict[str, Any],
        primary_output: Dict[str, Any],
        primary_latency_ms: float
    ):
        """Executes shadow model inside a strict timeout and exception boundary."""
        t0 = time.time()
        try:
            shadow_output = await asyncio.wait_for(
                self.shadow_model_fn(payload),
                timeout=self.shadow_timeout_sec
            )
            shadow_latency_ms = round((time.time() - t0) * 1000.0, 2)
            p_score = float(primary_output.get("score", 0.0))
            s_score = float(shadow_output.get("score", 0.0))
            score_delta = round(abs(p_score - s_score), 4)
            p_label = primary_output.get("label")
            s_label = shadow_output.get("label")
            label_match = (p_label == s_label)
            diverged = (score_delta > self.divergence_threshold) or (not label_match)

            self.audit_records.append({
                "request_id": request_id,
                "status": "OK",
                "primary_latency_ms": primary_latency_ms,
                "shadow_latency_ms": shadow_latency_ms,
                "score_delta": score_delta,
                "label_match": label_match,
                "diverged": diverged
            })

        except asyncio.TimeoutError:
            self.shadow_errors += 1
            self.audit_records.append({
                "request_id": request_id,
                "status": "SHADOW_TIMEOUT",
                "diverged": True
            })
        except Exception as exc:
            self.shadow_errors += 1
            self.audit_records.append({
                "request_id": request_id,
                "status": f"SHADOW_ERROR: {exc}",
                "diverged": True
            })

    async def flush_pending_shadow_tasks(self):
        """Awaits completion of all in-flight background shadow evaluations."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    def generate_promotion_report(self) -> Dict[str, Any]:
        """Summarizes champion-challenger parity, latency overhead, and promotion verdict."""
        completed = [r for r in self.audit_records if r["status"] == "OK"]
        if not completed:
            return {"promotion_ready": False, "reason": "No completed shadow evaluations"}

        avg_delta = round(sum(r["score_delta"] for r in completed) / len(completed), 4)
        label_agreement = round(
            sum(1 for r in completed if r["label_match"]) / len(completed) * 100.0, 2
        )
        avg_primary_ms = round(sum(r["primary_latency_ms"] for r in completed) / len(completed), 2)
        avg_shadow_ms = round(sum(r["shadow_latency_ms"] for r in completed) / len(completed), 2)
        divergence_count = sum(1 for r in self.audit_records if r["diverged"])
        promotion_ready = (
            self.shadow_errors == 0
            and label_agreement >= 90.0
            and avg_delta <= self.divergence_threshold
        )
        return {
            "total_primary_requests": self.total_primary_requests,
            "total_mirrored_requests": self.total_mirrored_requests,
            "shadow_errors_or_timeouts": self.shadow_errors,
            "label_agreement_pct": label_agreement,
            "mean_score_delta": avg_delta,
            "divergent_samples": divergence_count,
            "avg_primary_latency_ms": avg_primary_ms,
            "avg_shadow_latency_ms": avg_shadow_ms,
            "promotion_verdict": "READY_FOR_CANARY" if promotion_ready else "HOLD_FOR_REVIEW "
        }

if __name__ == "__main__":
    print("--- MLOps Safe Rollout: Shadow Traffic Mirror & Divergence Auditor ---\n")

    async def main():
        async def champion_fp32_model(payload: Dict[str, Any]) -> Dict[str, Any]:
            await asyncio.sleep(0.015)
            val = sum(payload["features"]) / len(payload["features"])
            return {"score": round(val, 4), "label": "APPROVE" if val >= 0.5 else "REJECT"}
        async def challenger_int8_model(payload: Dict[str, Any]) -> Dict[str, Any]:
            if payload.get("trigger_bug"):
                raise RuntimeError("INT8 quantization overflow on extreme outlier tensor")
            await asyncio.sleep(0.010)
            val = (sum(payload["features"]) / len(payload["features"])) + 0.012
            return {"score": round(val, 4), "label": "APPROVE" if val >= 0.5 else "REJECT"}

        mirror = ShadowTrafficMirror(
            primary_model_fn=champion_fp32_model,
            shadow_model_fn=challenger_int8_model,
            mirror_sample_rate=1.0,
            shadow_timeout_sec=0.15,
            divergence_threshold=0.05
        )

        print("Step 1: Dispatching 5 live production requests through ShadowTrafficMirror:")
        test_traffic = [
            ("req_01", {"features": [0.8, 0.9, 0.7]}),
            ("req_02", {"features": [0.2, 0.3, 0.1]}),
            ("req_03", {"features": [0.49, 0.49, 0.49]}), 
            ("req_04", {"features": [0.75, 0.80, 0.85]}),
            ("req_05", {"features": [0.99, 0.99, 0.99], "trigger_bug": True}) 
        ]

        for req_id, body in test_traffic:
            response = await mirror.infer(req_id, body)
            print(
                f"  Client Response [{req_id}] -> Served By: {response['served_by']} | "
                f"Label: {response['label']} | Score: {response['score']} ({response['primary_latency_ms']}ms)"
            )

        await mirror.flush_pending_shadow_tasks()
        print("\nShadow Comparison & Promotion Readiness Audit:")
        print(json.dumps(mirror.generate_promotion_report(), indent=2))

    asyncio.run(main())