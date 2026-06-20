"""FTSMem — FTS5 full-text search memory for AI agent long-term storage."""

from __future__ import annotations


def __getattr__(name: str):
    """Lazy imports so openai is not required unless using distiller/memory."""
    if name == "MemoryConfig":
        from fts_mem.core.config import MemoryConfig, get_config, clear_config

        return MemoryConfig
    if name == "get_config":
        from fts_mem.core.config import get_config, clear_config

        return get_config
    if name == "clear_config":
        from fts_mem.core.config import clear_config

        return clear_config
    if name == "Distiller":
        from fts_mem.distiller import Distiller

        return Distiller
    if name == "DistilledFact":
        from fts_mem.distiller import DistilledFact

        return DistilledFact
    if name == "FTSMemory":
        from fts_mem.memory.orchestrator import FTSMemory

        return FTSMemory
    if name == "RecallResult":
        from fts_mem.memory.orchestrator import RecallResult

        return RecallResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Distiller",
    "DistilledFact",
    "FTSMemory",
    "MemoryConfig",
    "RecallResult",
    "clear_config",
    "get_config",
]
