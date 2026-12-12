"""Dynamic micro-batching.

Requests that arrive within a few milliseconds of each other are scored in ONE model call.
A transformer on CPU scores 16 sentences much faster than 16 calls of one sentence, so under
load this raises throughput and cuts tail latency. With no load, a request waits at most
`max_wait_ms` (default 4 ms) before running alone.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class _Item:
    text: str
    future: asyncio.Future
    enqueued: float = field(default_factory=time.perf_counter)


class MicroBatcher:
    def __init__(self, predict_fn, max_batch: int = 32, max_wait_ms: float = 4.0, on_batch=None):
        self.predict_fn = predict_fn
        self.max_batch = max(1, max_batch)
        self.max_wait = max_wait_ms / 1000
        self.on_batch = on_batch
        self.queue: asyncio.Queue[_Item] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, text: str) -> tuple[np.ndarray, dict]:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put(_Item(text, fut))
        return await fut

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            items = [first]
            # everything that queued up while the previous batch was running goes in now
            while len(items) < self.max_batch and not self.queue.empty():
                items.append(self.queue.get_nowait())
            # then wait a little for more, measured from when this batch started forming
            deadline = time.perf_counter() + self.max_wait
            while len(items) < self.max_batch:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), remaining))
                except TimeoutError:
                    break
            t0 = time.perf_counter()
            try:
                probs = await loop.run_in_executor(None, self.predict_fn, [i.text for i in items])
            except Exception as e:  # noqa: BLE001 - every waiting request must be released
                for i in items:
                    if not i.future.done():
                        i.future.set_exception(e)
                continue
            model_ms = (time.perf_counter() - t0) * 1000
            if self.on_batch:
                self.on_batch(len(items), model_ms)
            for i, p in zip(items, probs, strict=True):
                if not i.future.done():
                    i.future.set_result((p, {"batch_size": len(items), "model_ms": round(model_ms, 3), "queue_ms": round((t0 - i.enqueued) * 1000, 3)}))
