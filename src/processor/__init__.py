"""
OTel Ingestion Processor (Steps 2 and 5).

Core processing logic that converts OpenTelemetry ResourceSpans into
Langfuse-native IngestionEvents. Handles S3 upload, queue dispatch,
trace/observation event generation, and deduplication.
"""

from .otel_ingestion_processor import OtelIngestionProcessor

__all__ = ["OtelIngestionProcessor"]
