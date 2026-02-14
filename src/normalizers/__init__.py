"""
ChatML normalization (Step 6).

Normalizes extracted input/output data into a unified ChatML message format
using a registry of provider-specific adapters.
"""

from .chatml_normalizer import (
    ChatMLNormalizer,
    normalize_input,
    normalize_output,
)

__all__ = ["ChatMLNormalizer", "normalize_input", "normalize_output"]
