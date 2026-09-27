"""
Shared library for NucleicBERT MCP scripts.

This library contains common utilities extracted and simplified from the repo code
to minimize dependencies while maintaining core functionality.
"""

__version__ = "1.0.0"
__author__ = "NucleicBERT MCP"

from . import io
from . import utils

__all__ = ['io', 'utils']