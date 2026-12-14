# MLOps Fault Isolation & Backpressure: Per-model concurrency compartments, bounded queues, and load shedding

import asyncio
import json
import time
from typing import Any, Callable, Coroutine, Dict, Optional

class BulkheadRejectedError(RuntimeError):
    """Raised when a bulkhead compartment and its bounded queue are saturated."""

class BulkheadCompartment:
    """
    Isolated concurrency pool for a single model endpoint or tenant tier.
    Caps active parallel executions and limits queued waiters to prevent resource starvation.
    """
    def __init__(
        self,
        pool_name: str,
        max_concurrent: int,
        max_queue_size: int = 2,
        queue_timeout_sec: float = 0.05
    ):
        if max_concurrent <= 0 or max_queue_size < 0:
            raise ValueError("max_concurrent must be > 0 and max_queue_size >= 0.")
        self.pool_name = pool_name
        self.max_concurrent = max_concurrent
        self.max_queue_size = max_queue_size
        self.queue_timeout_sec = queue_timeout_sec

        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_workers = 0
        self._waiting_requests = 0

        self.total_submitted = 0
        self.total_completed = 0
        self.shed_queue_full = 0
        self.shed_queue_timeout = 0
        self.peak_active_workers = 0

    async def execute(
        self,
        fn: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any
    ) -> Any:
        """Acquires an isolated bulkhead slot or sheds load immediately if saturated."""
        self.total_submitted += 1

        if self._active_workers >= self.max_concurrent and self._waiting_requests >= self.max_queue_size:
            self.shed_queue_full += 1
            raise BulkheadRejectedError(
                f"Bulkhead '{self.pool_name}' saturated (active={self._active_workers}/{self.max_concurrent}, "
                f"queued={self._waiting_requests}/{self.max_queue_size})."
            )

        self._waiting_requests += 1
        acquired = False
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_timeout_sec)
            acquired = True
        except asyncio.TimeoutError:
            self.shed_queue_timeout += 1
            raise BulkheadRejectedError(
                f"Bulkhead '{self.pool_name}' queue wait exceeded {self.queue_timeout_sec}s deadline."
            )
        finally:
            self._waiting_requests -= 1

        self._active_workers += 1
        if self._active_workers > self.peak_active_workers:
            self.peak_active_workers = self._active_workers

        try:
            result = await fn(*args, **kwargs)
            self.total_completed += 1
            return result
        finally:
            self._active_workers -= 1
            if acquired:
                self._semaphore.release()

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "pool_name": self.pool_name,
            "max_concurrent": self.max_concurrent,
            "max_queue_size": self.max_queue_size,
            "peak_active_workers": self.peak_active_workers,
            "total_submitted": self.total_submitted,
            "total_completed": self.total_completed,
            "shed_queue_full": self.shed_queue_full,
            "shed_queue_timeout": self.shed_queue_timeout
        }
class BulkheadGateway:
    """Routes multi-model inference traffic into isolated bulkhead compartments."""
    def __init__(self):
        self.compartments: Dict[str, BulkheadCompartment] = {}

    def register_compartment(
        self,
        pool_name: str,
        max_concurrent: int,
        max_queue_size: int = 2,
        queue_timeout_sec: float = 0.05
    ):
        self.compartments[pool_name] = BulkheadCompartment(
            pool_name=pool_name,
            max_concurrent=max_concurrent,
            max_queue_size=max_queue_size,
            queue_timeout_sec=queue_timeout_sec
        )

    async def dispatch(
        self,
        pool_name: str,
        request_id: str,
        fn: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any
    ) -> Dict[str, Any]:
        if pool_name not in self.compartments:
            raise KeyError(f"Unknown bulkhead compartment '{pool_name}'.")

        pool = self.compartments[pool_name]
        t0 = time.time()
        try:
            output = await pool.execute(fn, *args, **kwargs)
            latency_ms = round((time.time() - t0) * 1000.0, 2)
            return {
                "request_id": request_id,
                "pool": pool_name,
                "HTTP_Status": 200,
                "latency_ms": latency_ms,
                "output": output
            }
        except BulkheadRejectedError as exc:
            latency_ms = round((time.time() - t0) * 1000.0, 2)
            return {
                "request_id": request_id,
                "pool": pool_name,
                "HTTP_Status": 503,
                "latency_ms": latency_ms,
                "error": str(exc)
            }

    def audit_all_pools(self) -> Dict[str, Any]:
        return {name: pool.get_metrics() for name, pool in self.compartments.items()}

if __name__ == "__main__":
    print("--- MLOps Fault Isolation: Semaphore Bulkhead & Load-Shedding Gateway ---\n")

    async def main():
        gateway = BulkheadGateway()
        gateway.register_compartment("heavy_llm_summarizer", max_concurrent=2, max_queue_size=1, queue_timeout_sec=0.04)
        gateway.register_compartment("critical_fraud_scorer", max_concurrent=3, max_queue_size=2, queue_timeout_sec=0.10)

        async def slow_llm_inference(doc_id: str) -> Dict[str, Any]:
            await asyncio.sleep(0.08)
            return {"doc_id": doc_id, "summary_tokens": 128}

        async def fast_fraud_inference(tx_id: str) -> Dict[str, Any]:
            await asyncio.sleep(0.015)
            return {"tx_id": tx_id, "risk_score": 0.04}

        print("Step 1: Flooding 'heavy_llm_summarizer' with 6 concurrent requests while sending 3 critical fraud checks:")
        llm_tasks = [
            asyncio.create_task(gateway.dispatch("heavy_llm_summarizer", f"llm_req_{i}", slow_llm_inference, f"doc_{i}"))
            for i in range(1, 7)
        ]
        fraud_tasks = [
            asyncio.create_task(gateway.dispatch("critical_fraud_scorer", f"fraud_req_{j}", fast_fraud_inference, f"tx_{j}"))
            for j in range(1, 4)
        ]

        llm_results = await asyncio.gather(*llm_tasks)
        fraud_results = await asyncio.gather(*fraud_tasks)

        print("\nHeavy LLM Pool Outcomes (Excess traffic shed cleanly with 503):")
        for res in llm_results:
            status_tag = "200 OK" if res["HTTP_Status"] == 200 else "503 SHED"
            print(f"[{res['request_id']}] -> {status_tag} ({res['latency_ms']}ms)")

        print("\nCritical Fraud Pool Outcomes (100% isolated from LLM surge):")
        for res in fraud_results:
            status_tag = "200 OK" if res["HTTP_Status"] == 200 else "503 SHED"
            print(f"[{res['request_id']}] -> {status_tag} ({res['latency_ms']}ms)")

        print("\nBulkhead Compartment Isolation & Load-Shedding Report:")
        print(json.dumps(gateway.audit_all_pools(), indent=2))

    asyncio.run(main())