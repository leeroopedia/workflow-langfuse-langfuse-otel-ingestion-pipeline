"""
Framework detection and observation type mapping (Step 3).

The ObservationTypeMapperRegistry uses a priority-based system to detect
the originating AI framework from OTel span attributes and map each span
to the appropriate Langfuse observation type.
"""

from .observation_type_mapper import (
    ObservationTypeMapperRegistry,
    ObservationTypeMapper,
    SimpleAttributeMapper,
    CustomAttributeMapper,
)

__all__ = [
    "ObservationTypeMapperRegistry",
    "ObservationTypeMapper",
    "SimpleAttributeMapper",
    "CustomAttributeMapper",
]
