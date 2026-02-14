"""
Queue Dispatcher (Step 2)

Handles S3 upload and Redis queue dispatch for OTel ingestion jobs.
The raw ResourceSpans payload is uploaded to S3 and a lightweight job
reference is dispatched to the sharded ingestion queue.

In production Langfuse, this uses:
- S3/MinIO for blob storage
- BullMQ for Redis-backed job queues
- Sharding for horizontal scaling

Reference:
  - packages/shared/src/server/otel/OtelIngestionProcessor.ts:L141-173
  - packages/shared/src/server/redis/otelIngestionQueue.ts
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


class QueueDispatcher:
    """
    Dispatches OTel ingestion jobs to a processing queue.

    Performs two operations:
    1. Uploads the raw ResourceSpans payload to blob storage (S3)
    2. Enqueues a job with the storage reference to Redis

    The job message is kept small (just a file key + auth context),
    preventing Redis memory pressure from large payloads.

    This is a simplified local implementation. In production, this
    would interface with S3 and BullMQ.
    """

    def __init__(
        self,
        *,
        storage_backend: StorageBackend | None = None,
        queue_backend: QueueBackend | None = None,
    ) -> None:
        self._storage = storage_backend or LocalStorageBackend()
        self._queue = queue_backend or LocalQueueBackend()

    def dispatch(
        self,
        *,
        resource_spans: list[dict[str, Any]],
        project_id: str,
        public_key: str | None = None,
        org_id: str | None = None,
    ) -> str:
        """
        Upload resource spans to storage and dispatch a queue job.

        Args:
            resource_spans: Serializable list of ResourceSpan dicts.
            project_id: ID of the project owning these spans.
            public_key: Optional public API key.
            org_id: Optional organization ID.

        Returns:
            The file key where the payload was stored.
        """
        # Generate storage path: otel/{project_id}/{date}/{uuid}.json
        now = datetime.now(timezone.utc)
        file_key = (
            f"otel/{project_id}/"
            f"{now.year}/{now.month:02d}/{now.day:02d}/"
            f"{now.hour:02d}/{now.minute:02d}/"
            f"{uuid.uuid4()}.json"
        )

        # Upload to storage
        payload = json.dumps(resource_spans)
        self._storage.upload(file_key, payload)
        logger.info("Uploaded %d bytes to %s", len(payload), file_key)

        # Dispatch queue job
        job = {
            "id": str(uuid.uuid4()),
            "timestamp": now.isoformat(),
            "name": "otel-ingestion-job",
            "payload": {
                "data": {
                    "fileKey": file_key,
                    "publicKey": public_key,
                },
                "authCheck": {
                    "validKey": True,
                    "scope": {
                        "projectId": project_id,
                        "accessLevel": "project",
                        "orgId": org_id,
                    },
                },
            },
        }
        self._queue.add(job)
        logger.info("Dispatched job %s for project %s", job["id"], project_id)

        return file_key


class StorageBackend:
    """Abstract interface for blob storage."""

    def upload(self, key: str, data: str) -> None:
        raise NotImplementedError

    def download(self, key: str) -> str:
        raise NotImplementedError


class QueueBackend:
    """Abstract interface for job queue."""

    def add(self, job: dict[str, Any]) -> None:
        raise NotImplementedError

    def get_pending(self) -> list[dict[str, Any]]:
        raise NotImplementedError


class LocalStorageBackend(StorageBackend):
    """In-memory storage backend for local development and testing."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def upload(self, key: str, data: str) -> None:
        self._store[key] = data

    def download(self, key: str) -> str:
        if key not in self._store:
            raise FileNotFoundError(f"No file found at key: {key}")
        return self._store[key]


class LocalQueueBackend(QueueBackend):
    """In-memory queue backend for local development and testing."""

    def __init__(self) -> None:
        self._jobs: list[dict[str, Any]] = []

    def add(self, job: dict[str, Any]) -> None:
        self._jobs.append(job)

    def get_pending(self) -> list[dict[str, Any]]:
        return list(self._jobs)
