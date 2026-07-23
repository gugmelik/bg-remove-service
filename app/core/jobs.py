"""Async job queue: submit-and-poll processing for bursty / large workloads.

The HTTP handler accepts an upload, enqueues a job, and returns a job id
immediately; a pool of worker tasks pulls from the queue and runs the *same*
`RemoverService` used by the synchronous endpoint. This keeps the API responsive
under load and decouples request intake from GPU throughput.

Seams for scale-out:
  - `JobStore` — in-memory here; swap for Redis/DB so jobs survive restarts and
    are shared across replicas.
  - the queue — an `asyncio.Queue` here; a Redis/SQS-backed queue lets *separate*
    GPU worker processes consume it, which is what an autoscaler scales on
    (`bgremove_queue_depth`).
"""

from __future__ import annotations

import abc
import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from app.core.errors import BackgroundRemovalError
from app.core.metrics import Metrics
from app.core.remover_service import Background, RemoverService
from app.core import image_ops

log = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


@dataclass
class Job:
    id: str
    status: JobStatus = JobStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    # Result (populated when DONE)
    result: Optional[bytes] = None
    media_type: Optional[str] = None
    meta: dict = field(default_factory=dict)
    # Failure (populated when ERROR)
    error: Optional[str] = None
    error_code: Optional[str] = None

    def public_dict(self) -> dict:
        """Status view (never includes the raw image bytes)."""
        d = {
            "job_id": self.id,
            "status": self.status.value,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }
        if self.status is JobStatus.DONE:
            d["meta"] = self.meta
            d["result_url"] = f"/v1/jobs/{self.id}/result"
        elif self.status is JobStatus.ERROR:
            d["error"] = self.error
            d["code"] = self.error_code
        return d


class JobStore(abc.ABC):
    @abc.abstractmethod
    def create(self) -> Job: ...
    @abc.abstractmethod
    def get(self, job_id: str) -> Optional[Job]: ...
    @abc.abstractmethod
    def purge_expired(self, ttl_seconds: int) -> int: ...


class InMemoryJobStore(JobStore):
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}

    def create(self) -> Job:
        job = Job(id=uuid.uuid4().hex)
        self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def purge_expired(self, ttl_seconds: int) -> int:
        cutoff = time.time() - ttl_seconds
        stale = [
            j.id
            for j in self._jobs.values()
            if j.finished_at is not None and j.finished_at < cutoff
        ]
        for jid in stale:
            del self._jobs[jid]
        return len(stale)


@dataclass
class _QueueItem:
    job_id: str
    data: bytes
    background: Background
    output_format: image_ops.OutputFormat


class JobManager:
    """Owns the queue, the worker pool, and a periodic TTL sweeper."""

    def __init__(
        self,
        service: RemoverService,
        *,
        store: Optional[JobStore] = None,
        workers: int = 2,
        queue_maxsize: int = 256,
        ttl_seconds: int = 3600,
        metrics: Optional[Metrics] = None,
    ) -> None:
        self._service = service
        self._store = store or InMemoryJobStore()
        self._n_workers = max(1, workers)
        self._queue: asyncio.Queue[_QueueItem] = asyncio.Queue(maxsize=queue_maxsize)
        self._ttl = ttl_seconds
        self._metrics = metrics
        self._tasks: list[asyncio.Task] = []
        self._inflight = 0

    # --- lifecycle ---
    async def start(self) -> None:
        for i in range(self._n_workers):
            self._tasks.append(asyncio.create_task(self._worker(i), name=f"job-worker-{i}"))
        self._tasks.append(asyncio.create_task(self._sweeper(), name="job-sweeper"))
        log.info("Job manager started", extra={"workers": self._n_workers})

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks.clear()

    # --- API ---
    def get(self, job_id: str) -> Optional[Job]:
        return self._store.get(job_id)

    async def submit(
        self, data: bytes, *, background: Background, output_format: image_ops.OutputFormat
    ) -> Job:
        """Enqueue a job. Raises asyncio.QueueFull if the queue is saturated."""
        job = self._store.create()
        self._queue.put_nowait(
            _QueueItem(job.id, data, background, output_format)
        )
        self._update_depth()
        return job

    # --- internals ---
    def _update_depth(self) -> None:
        if self._metrics:
            self._metrics.set_queue_depth(self._queue.qsize())
            self._metrics.set_jobs_inflight(self._inflight)

    async def _worker(self, idx: int) -> None:
        while True:
            item = await self._queue.get()
            self._inflight += 1
            self._update_depth()
            job = self._store.get(item.job_id)
            try:
                if job is None:  # purged before it ran
                    continue
                job.status = JobStatus.PROCESSING
                encoded, meta = await self._service.remove_background(
                    item.data,
                    background=item.background,
                    output_format=item.output_format,
                )
                job.result = encoded
                job.media_type = image_ops.media_type_for(item.output_format)
                job.meta = meta
                job.status = JobStatus.DONE
            except BackgroundRemovalError as exc:
                job.status = JobStatus.ERROR
                job.error = str(exc)
                job.error_code = exc.code
            except Exception as exc:  # noqa: BLE001
                log.exception("Job failed unexpectedly", extra={"job_id": item.job_id})
                job.status = JobStatus.ERROR
                job.error = "internal error"
                job.error_code = "internal_error"
            finally:
                if job is not None:
                    job.finished_at = time.time()
                self._inflight -= 1
                self._queue.task_done()
                self._update_depth()

    async def _sweeper(self) -> None:
        while True:
            await asyncio.sleep(min(self._ttl, 300))
            try:
                removed = self._store.purge_expired(self._ttl)
                if removed:
                    log.info("Purged expired jobs", extra={"count": removed})
            except Exception:  # noqa: BLE001
                log.exception("Job sweep failed")
