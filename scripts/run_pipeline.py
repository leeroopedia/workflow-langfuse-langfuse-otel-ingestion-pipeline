#!/usr/bin/env python3
"""
Run the OTel Ingestion Pipeline

Processes an OpenTelemetry ExportTraceServiceRequest JSON file through the
full Langfuse OTel ingestion pipeline, outputting the resulting Langfuse
ingestion events.

Usage:
    python scripts/run_pipeline.py --input spans.json --project-id my-project
    python scripts/run_pipeline.py --input spans.json --project-id my-project --output events.json
    python scripts/run_pipeline.py --help

The input file should contain a JSON object with a "resourceSpans" key,
matching the OTel ExportTraceServiceRequest format.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.processor import OtelIngestionProcessor
from src.processor.otel_ingestion_processor import ProcessorConfig
from src.utils.types import ResourceSpan

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input JSON file containing OTel ExportTraceServiceRequest",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to output JSON file for generated events (default: stdout)",
    )
    parser.add_argument(
        "--project-id", "-p",
        default="demo-project",
        help="Project ID to associate with events (default: demo-project)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load input
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    logger.info("Loading OTel spans from %s", input_path)
    with open(input_path) as f:
        data = json.load(f)

    # Parse resource spans
    raw_spans = data.get("resourceSpans", data if isinstance(data, list) else [])
    if not raw_spans:
        logger.warning("No resourceSpans found in input file")
        sys.exit(0)

    resource_spans = [ResourceSpan.from_dict(s) for s in raw_spans if s]
    total_spans = sum(rs.total_span_count() for rs in resource_spans)
    logger.info(
        "Parsed %d resource spans containing %d total spans",
        len(resource_spans), total_spans,
    )

    # Process through pipeline
    processor = OtelIngestionProcessor(
        ProcessorConfig(project_id=args.project_id)
    )
    events = processor.process_to_ingestion_events(resource_spans)

    # Format output
    output_data = {
        "metadata": {
            "project_id": args.project_id,
            "input_file": str(input_path),
            "resource_span_count": len(resource_spans),
            "total_span_count": total_spans,
            "output_event_count": len(events),
            "stats": {
                "trace_events": processor.stats.trace_events,
                "observation_events": processor.stats.observation_events,
                "shallow_traces": processor.stats.shallow_traces,
                "full_traces": processor.stats.full_traces,
                "deduplicated": processor.stats.deduplicated,
            },
        },
        "events": [
            {
                "id": e.id,
                "type": e.type,
                "timestamp": e.timestamp,
                "body": e.body,
            }
            for e in events
        ],
    }

    # Output results
    output_json = json.dumps(output_data, indent=2, default=str)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(output_json)
        logger.info("Wrote %d events to %s", len(events), output_path)
    else:
        print(output_json)

    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
