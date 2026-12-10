"""Standalone H3 compiler: structural parsing, spatial planning and candidate prose.

The strict path remains fail-closed; the group-based candidate is explicitly
experimental and never replaces the resolved geometry.
"""
from .ir import CompileError
from .parse_v4 import parse_v4

__all__ = ['CompileError', 'parse_v4']
