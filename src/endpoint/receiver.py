"""
OTel Endpoint Receiver (Step 1)

Receives ExportTraceServiceRequest payloads via HTTP POST.
Supports both Protobuf and JSON content types with gzip decompression.

Reference: web/src/pages/api/public/otel/v1/traces/index.ts
"""

import gzip
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from src.utils.types import ResourceSpan

logger = logging.getLogger(__name__)

# Supported content types for OTel span ingestion
SUPPORTED_CONTENT_TYPES = {"application/json", "application/x-protobuf"}


@dataclass
class ParsedRequest:
    """Result of parsing an incoming OTel request."""

    resource_spans: list[ResourceSpan]
    project_id: str
    public_key: str | None = None
    org_id: str | None = None
    propagated_headers: dict[str, str] = field(default_factory=dict)


class OtelEndpointReceiver:
    """
    Handles incoming OTel trace export requests.

    Performs:
    - Content-type validation (JSON or Protobuf)
    - Gzip decompression if Content-Encoding indicates gzip
    - Payload parsing into ResourceSpan structures
    - Project authentication context extraction

    In Langfuse, this is implemented as a Next.js API route using
    createAuthedProjectAPIRoute with rate limiting on the 'ingestion' resource.
    """

    def parse_request(
        self,
        *,
        body: bytes,
        content_type: str,
        content_encoding: str | None = None,
        auth_context: dict[str, Any],
        propagated_headers: dict[str, str] | None = None,
    ) -> ParsedRequest:
        """
        Parse an incoming OTel ExportTraceServiceRequest.

        Args:
            body: Raw request body bytes.
            content_type: HTTP Content-Type header value.
            content_encoding: HTTP Content-Encoding header value (e.g. 'gzip').
            auth_context: Authenticated project context with projectId, orgId, etc.
            propagated_headers: Optional headers to propagate for downstream processing.

        Returns:
            ParsedRequest with extracted resource spans and auth context.

        Raises:
            ValueError: If content type is unsupported or payload is malformed.
        """
        # Step 1: Validate content type
        normalized_content_type = content_type.lower().strip()
        if not any(ct in normalized_content_type for ct in SUPPORTED_CONTENT_TYPES):
            raise ValueError(
                f"Unsupported content type: {content_type}. "
                f"Expected one of: {SUPPORTED_CONTENT_TYPES}"
            )

        # Step 2: Decompress if gzip-encoded
        if content_encoding and "gzip" in content_encoding.lower():
            try:
                body = gzip.decompress(body)
                logger.debug("Successfully decompressed gzip body")
            except Exception as e:
                raise ValueError(f"Failed to decompress gzip body: {e}") from e

        # Step 3: Parse based on content type
        resource_spans = self._parse_body(body, normalized_content_type)

        if not resource_spans:
            logger.debug("Received empty resourceSpans payload")
            return ParsedRequest(
                resource_spans=[],
                project_id=auth_context["project_id"],
            )

        logger.info(
            "Parsed %d resource spans for project %s",
            len(resource_spans),
            auth_context["project_id"],
        )

        return ParsedRequest(
            resource_spans=resource_spans,
            project_id=auth_context["project_id"],
            public_key=auth_context.get("public_key"),
            org_id=auth_context.get("org_id"),
            propagated_headers=propagated_headers or {},
        )

    def _parse_body(
        self, body: bytes, content_type: str
    ) -> list[ResourceSpan]:
        """Parse the request body based on content type."""
        if "application/json" in content_type:
            return self._parse_json(body)
        elif "application/x-protobuf" in content_type:
            return self._parse_protobuf(body)
        else:
            raise ValueError(f"Cannot parse content type: {content_type}")

    def _parse_json(self, body: bytes) -> list[ResourceSpan]:
        """
        Parse JSON-encoded ExportTraceServiceRequest.

        Expected format: { "resourceSpans": [...] }
        """
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"Failed to parse OTel JSON: {e}") from e

        raw_spans = parsed.get("resourceSpans", [])
        if not isinstance(raw_spans, list):
            raise ValueError("resourceSpans must be an array")

        return [ResourceSpan.from_dict(s) for s in raw_spans if s]

    def _parse_protobuf(self, body: bytes) -> list[ResourceSpan]:
        """
        Parse Protobuf-encoded ExportTraceServiceRequest.

        Note: In production Langfuse, this uses compiled protobuf definitions
        from @opentelemetry/proto. This implementation provides a JSON fallback
        for demonstration purposes. For full protobuf support, install the
        opentelemetry-proto package.
        """
        try:
            # Attempt protobuf parsing via opentelemetry-proto if available
            from opentelemetry.proto.collector.trace.v1 import (
                trace_service_pb2,
            )

            request = trace_service_pb2.ExportTraceServiceRequest()
            request.ParseFromString(body)

            # Convert protobuf to dict representation
            from google.protobuf.json_format import MessageToDict

            parsed = MessageToDict(request)
            raw_spans = parsed.get("resourceSpans", [])
            return [ResourceSpan.from_dict(s) for s in raw_spans if s]

        except ImportError:
            logger.warning(
                "opentelemetry-proto not installed. "
                "Protobuf parsing unavailable. Install with: "
                "pip install opentelemetry-proto"
            )
            raise ValueError(
                "Protobuf parsing requires opentelemetry-proto package. "
                "Install with: pip install opentelemetry-proto"
            )
