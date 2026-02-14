"""
Input/output extraction from OTel spans (Step 4).

Extracts input and output data from span attributes using framework-specific
attribute keys. Supports 20+ AI framework formats.
"""

from .input_output_extractor import InputOutputExtractor

__all__ = ["InputOutputExtractor"]
