# MLOps Inference Serving & GPU Optimization: Dual-trigger batch coalescing, deadline timeouts, and Future demultiplexing

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, Optional


@dataclass
class BatchItem:
    """Represents a single queued inference request paired with its caller Future."""
    request_id: str
    payload: List[float]
    enqueued_at: float
    future: asyncio.Future


class DynamicMicroBatcher:
    """
    Coalesces individual asynchronous inference requests into dynamic micro-batches
    bounded by both max_batch_size and max_wait_ms latency deadlines.
    """
    def __init__(
        self,
        batch_inference_fn: Callable[[List[List[float]]], Coroutine[Any, Any, List[Dict[str, Any]]]],
        max_batch_size: int = 4,
        max_wait_ms: float = 25.0
    ):
        if max_batch_size <= 0 or max_wait_ms <= 0:
            raise ValueError("max_batch_size and max_wait_ms must be strictly positive.")
        self.batch_inference_fn = batch_inference_fn
        self.max_batch_size = max_batch_size
        self.max_wait_sec = max_wait_ms / 1000.0

        self._queue: asyncio.Queue[BatchItem] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False

        self.total_requests = 0
        self.total_batches = 0
        self.size_triggered_flushes = 0
        self.deadline_triggered_flushes = 0
        self.batch_sizes_history: List[int] = []

    async def start(self):
        """Starts the background micro-batch assembly worker."""
        if not self._running:
            self._running = True
            self._worker_task = asyncio.create_task(self._batch_assembly_loop())

    async def stop(self):
        """Gracefully halts the background assembly loop."""
        self._running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def submit(self, request_id: str, payload: List[float]) -> Dict[str, Any]:
        """Enqueues a single request and awaits its demultiplexed batch result."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        item = BatchItem(
            request_id=request_id,
            payload=payload,
            enqueued_at=time.time(),
            future=fut
        )
        self.total_requests += 1
        await self._queue.put(item)
        return await fut

    async def _batch_assembly_loop(self):
        """Collects items until max_batch_size is reached or max_wait_sec expires."""
        while self._running:
            batch: List[BatchItem] = []
            try:
                first_item = await self._queue.get()
            except asyncio.CancelledError:
                break

            batch.append(first_item)
            deadline = first_item.enqueued_at + self.max_wait_sec
            flush_reason = "DEADLINE_TIMEOUT"

            while len(batch) < self.max_batch_size:
                remaining_time = deadline - time.time()
                if remaining_time <= 0:
                    flush_reason = "DEADLINE_TIMEOUT"
                    break
                try:
                    next_item = await asyncio.wait_for(self._queue.get(), timeout=remaining_time)
                    batch.append(next_item)
                    if len(batch) == self.max_batch_size:
                        flush_reason = "MAX_BATCH_SIZE"
                except asyncio.TimeoutError:
                    flush_reason = "DEADLINE_TIMEOUT"
                    break

            await self._dispatch_batch(batch, flush_reason)

    async def _dispatch_batch(self, batch: List[BatchItem], flush_reason: str):
        """Executes vectorized inference on the batch and resolves individual Futures."""
        self.total_batches += 1
        batch_len = len(batch)
        self.batch_sizes_history.append(batch_len)

        if flush_reason == "MAX_BATCH_SIZE":
            self.size_triggered_flushes += 1
        else:
            self.deadline_triggered_flushes += 1

        inputs = [item.payload for item in batch]
        t0 = time.time()

        try:
            outputs = await self.batch_inference_fn(inputs)
            if len(outputs) != batch_len:
                raise RuntimeError(f"Batch output mismatch: expected {batch_len}, got {len(outputs)}")

            batch_latency_ms = round((time.time() - t0) * 1000.0, 2)
            print(
                f"  ⚡ [BATCH #{self.total_batches}] Size: {batch_len}/{self.max_batch_size} "
                f"| Trigger: {flush_reason} | Forward Pass: {batch_latency_ms}ms"
            )

            for item, result in zip(batch, outputs):
                if not item.future.done():
                    queue_wait_ms = round((time.time() - item.enqueued_at) * 1000.0, 2)
                    enriched = {
                        **result,
                        "request_id": item.request_id,
                        "batch_size": batch_len,
                        "total_wait_ms": queue_wait_ms
                    }
                    item.future.set_result(enriched)

        except Exception as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)

    def get_telemetry(self) -> Dict[str, Any]:
        avg_batch = (
            round(sum(self.batch_sizes_history) / len(self.batch_sizes_history), 2)
            if self.batch_sizes_history else 0.0
        )
        return {
            "total_requests_processed": self.total_requests,
            "total_batches_dispatched": self.total_batches,
            "average_batch_size": avg_batch,
            "max_batch_capacity": self.max_batch_size,
            "size_triggered_flushes": self.size_triggered_flushes,
            "deadline_triggered_flushes": self.deadline_triggered_flushes
        }
if __name__ == "__main__":
    print("--- MLOps Serving Optimization: Dynamic Inference Micro-Batcher ---\n")

    async def main():
        async def gpu_vectorized_forward(batch_inputs: List[List[float]]) -> List[Dict[str, Any]]:
            await asyncio.sleep(0.02)
            return [
                {"prediction": round(sum(vec) / len(vec), 4), "status": "ok"}
                for vec in batch_inputs
            ]

        batcher = DynamicMicroBatcher(
            batch_inference_fn=gpu_vectorized_forward,
            max_batch_size=4,
            max_wait_ms=30.0
        )
        await batcher.start()

        print("Step 1: Sending concurrent burst of 6 inference requests:")
        burst_tasks = [
            asyncio.create_task(batcher.submit(f"req_burst_{i}", [0.1 * i, 0.5, 0.9]))
            for i in range(1, 7)
        ]
        burst_results = await asyncio.gather(*burst_tasks)
        for res in burst_results[:2]:
            print(f"Sample Result -> {res}")
        print("\nStep 2: Sending isolated single request under low traffic:")
        single_res = await batcher.submit("req_solo_99", [0.85, 0.92, 0.78])
        print(f"Solo Result -> {single_res}")
        await batcher.stop()
        print("\nMicro-Batcher Efficiency & GPU Utilization Report:")
        print(json.dumps(batcher.get_telemetry(), indent=2))

    asyncio.run(main())