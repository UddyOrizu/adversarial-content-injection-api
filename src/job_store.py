import asyncio
from typing import Optional

from models import InjectResponse, JobStatus

_store: dict[str, InjectResponse] = {}
_lock: asyncio.Lock | None = None


def _get_lock() -> asyncio.Lock:
    """Lazily initialise the lock so it binds to the running event loop."""
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


async def create_job(job_id: str) -> InjectResponse:
    async with _get_lock():
        job = InjectResponse(job_id=job_id, status=JobStatus.pending)
        _store[job_id] = job
        return job


async def update_job(job_id: str, **kwargs) -> Optional[InjectResponse]:
    """Merge kwargs into the existing job record and return the updated job."""
    async with _get_lock():
        if job_id not in _store:
            return None
        updated = {**_store[job_id].model_dump(), **kwargs}
        _store[job_id] = InjectResponse(**updated)
        return _store[job_id]


async def get_job(job_id: str) -> Optional[InjectResponse]:
    async with _get_lock():
        return _store.get(job_id)


async def list_jobs() -> list[InjectResponse]:
    async with _get_lock():
        return list(_store.values())
