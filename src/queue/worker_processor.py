"""
Worker Processor (Step 7)

Processes OTel ingestion jobs from the queue. Downloads resource spans
from S3, runs them through the OTel ingestion processor, and writes
the resulting events to the data stores.

In production Langfuse:
- Observations go directly to ClickHouse via IngestionService.mergeAndWrite
- Traces go through processEventBatch for dual-database storage
- Observation-level evaluations are scheduled if configured

Reference: worker/src/queues/otelIngestionQueue.ts
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from src.processor import OtelIngestionProcessor
from src.processor.otel_ingestion_processor import ProcessorConfig
from src.utils.types import IngestionEvent, ResourceSpan

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Result of processing a single queue job."""

    project_id: str
    file_key: str
    trace_events: list[IngestionEvent] = field(default_factory=list)
    observation_events: list[IngestionEvent] = field(default_factory=list)
    total_events: int = 0
    success: bool = True
    error: str | None = None


class WorkerProcessor:
    """
    Processes OTel ingestion queue jobs.

    Each job represents a batch of OTel resource spans stored in S3.
    The processor:
    1. Downloads the ResourceSpans from storage
    2. Converts them to Langfuse ingestion events
    3. Splits events into traces and observations
    4. Outputs the events for downstream storage

    In production Langfuse, this is a BullMQ job processor. This
    implementation provides the same processing logic without the
    BullMQ dependency.
    """

    def __init__(
        self,
        storage_backend: Any | None = None,
    ) -> None:
        self._storage = storage_backend

    def process_job(self, job: dict[str, Any]) -> ProcessingResult:
        """
        Process a single OTel ingestion queue job.

        Args:
            job: Queue job dict with payload containing fileKey and authCheck.

        Returns:
            ProcessingResult with generated events and status.
        """
        try:
            payload = job.get("payload", {})
            project_id = payload.get("authCheck", {}).get("scope", {}).get("projectId", "")
            public_key = payload.get("data", {}).get("publicKey")
            file_key = payload.get("data", {}).get("fileKey", "")

            logger.info("Processing job for project %s, file %s", project_id, file_key)

            # Download from storage
            raw_data = self._download_data(file_key)
            parsed_spans = json.loads(raw_data)

            # Parse into ResourceSpan objects
            resource_spans = [
                ResourceSpan.from_dict(s) for s in parsed_spans if s
            ]

            # Process through the OTel ingestion processor
            processor = OtelIngestionProcessor(
                ProcessorConfig(
                    project_id=project_id,
                    public_key=public_key,
                )
            )
            events = processor.process_to_ingestion_events(resource_spans)

            # Split into traces and observations
            traces = [e for e in events if e.type == "trace-create"]
            observations = [e for e in events if e.type != "trace-create"]

            logger.info(
                "Processed %d events (%d traces, %d observations) for project %s",
                len(events), len(traces), len(observations), project_id,
            )

            return ProcessingResult(
                project_id=project_id,
                file_key=file_key,
                trace_events=traces,
                observation_events=observations,
                total_events=len(events),
            )

        except Exception as e:
            logger.error("Failed to process job: %s", e, exc_info=True)
            return ProcessingResult(
                project_id=job.get("payload", {}).get("authCheck", {}).get("scope", {}).get("projectId", ""),
                file_key=job.get("payload", {}).get("data", {}).get("fileKey", ""),
                success=False,
                error=str(e),
            )

    def _download_data(self, file_key: str) -> str:
        """Download data from storage backend."""
        if self._storage is None:
            raise RuntimeError(
                "No storage backend configured. "
                "Provide a storage_backend to WorkerProcessor."
            )
        return self._storage.download(file_key)

    def process_resource_spans_directly(
        self,
        *,
        resource_spans: list[ResourceSpan],
        project_id: str,
        public_key: str | None = None,
    ) -> ProcessingResult:
        """
        Process ResourceSpans directly without queue/storage intermediary.

        Useful for testing or synchronous processing scenarios.

        Args:
            resource_spans: Pre-parsed ResourceSpan objects.
            project_id: Project ID for the events.
            public_key: Optional public API key.

        Returns:
            ProcessingResult with generated events.
        """
        processor = OtelIngestionProcessor(
            ProcessorConfig(
                project_id=project_id,
                public_key=public_key,
            )
        )
        events = processor.process_to_ingestion_events(resource_spans)

        traces = [e for e in events if e.type == "trace-create"]
        observations = [e for e in events if e.type != "trace-create"]

        return ProcessingResult(
            project_id=project_id,
            file_key="<direct>",
            trace_events=traces,
            observation_events=observations,
            total_events=len(events),
        )
