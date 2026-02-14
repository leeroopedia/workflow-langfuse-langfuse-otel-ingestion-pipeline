#!/usr/bin/env python3
"""
Inspect the Observation Type Mapper Registry

Displays all registered framework detection mappers with their priorities
and tests them against sample span attributes.

Usage:
    python scripts/inspect_mappers.py
    python scripts/inspect_mappers.py --test-attributes '{"gen_ai.operation.name": "chat"}'
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mappers import ObservationTypeMapperRegistry


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--test-attributes",
        default=None,
        help="JSON string of span attributes to test against mappers",
    )
    parser.add_argument(
        "--test-resource-attributes",
        default=None,
        help="JSON string of resource attributes to test against mappers",
    )
    args = parser.parse_args()

    registry = ObservationTypeMapperRegistry()
    mappers = registry.get_mappers()

    print("=" * 70)
    print("Observation Type Mapper Registry")
    print("=" * 70)
    print()

    sorted_mappers = sorted(mappers, key=lambda m: m.priority)
    for mapper in sorted_mappers:
        print(f"  P{mapper.priority}: {mapper.name} ({type(mapper).__name__})")

    print()
    print(f"Default fallback: SPAN")
    print(f"Total mappers: {len(mappers)}")

    if args.test_attributes:
        print()
        print("=" * 70)
        print("Testing attributes against mappers")
        print("=" * 70)
        print()

        attributes = json.loads(args.test_attributes)
        resource_attrs = (
            json.loads(args.test_resource_attributes)
            if args.test_resource_attributes
            else {}
        )

        print(f"  Span attributes: {json.dumps(attributes, indent=4)}")
        if resource_attrs:
            print(f"  Resource attributes: {json.dumps(resource_attrs, indent=4)}")
        print()

        result = registry.map_to_observation_type(attributes, resource_attrs)
        print(f"  Result: {result}")

        # Show which mappers matched
        print()
        print("  Mapper evaluation:")
        for mapper in sorted_mappers:
            can_map = mapper.can_map(attributes, resource_attrs)
            if can_map:
                mapped = mapper.map_to_observation_type(attributes, resource_attrs)
                print(f"    P{mapper.priority} {mapper.name}: CAN MAP → {mapped}")
            else:
                print(f"    P{mapper.priority} {mapper.name}: skip")


if __name__ == "__main__":
    main()
