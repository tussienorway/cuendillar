"""Cuendillar: Ultra-lightweight standalone long-term memory engine (C99 SSE2 + Python stdlib + SQLite FTS5)."""
from __future__ import annotations

from .engine import CuendillarEngine
from .lexicon import CDLXEncoder
from .models import MemoryRecord, RecallHit
from .store import CuendillarStore

__version__ = "1.0.0"

__all__ = ["__version__", "CDLXEncoder", "CuendillarEngine", "CuendillarStore", "MemoryRecord", "RecallHit"]
