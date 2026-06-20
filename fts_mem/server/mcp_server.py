"""MCP Server — FTS5 Memory for AI Agents

Expose long-term memory via FastMCP tools so LLMs can
store, retrieve and manage persistent facts that survive across sessions.

Retrieval uses SQLite FTS5 full-text search (BM25 ranking with hybrid
scoring: text relevance + Hebbian magnitude boost + temporal recency).
"""

from __future__ import annotations  # type: ignore
import json  # type: ignore
from mcp.server.fastmcp import FastMCP  # type: ignore
from fts_mem.core.config import detect_region  # type: ignore
from fts_mem.distiller import Distiller
from fts_mem.memory.orchestrator import FTSMemory

# ── Server instance ───────────────────────────────────

mcp = FastMCP("fts-mem")


def _memory() -> FTSMemory:  # type: ignore
    if not hasattr(_memory, "_c"):  # type: ignore
        import os as _os  # type: ignore

        dpath = _os.path.expanduser(  # type: ignore
            _os.environ.get("FTS_MEM_DB") or _os.environ.get(  # type: ignore
                "HOLO_MEM_DB"
            ) or "~/.fts_mem.db"
        )  # type: ignore
        dims = int(_os.environ.get("FTS_MEM_DIMENSIONS", "1024"))  # type: ignore
        _memory._c = FTSMemory(dimensions=dims, db_path=dpath)  # type: ignore
    return _memory._c


def _region(r: str | None = None) -> str:  # type: ignore
    """Return explicit region, or auto-detect from cwd/project config."""
    return r if r else detect_region()


# ── Tool: remember ──────────────────────────────────────


@mcp.tool(  # type: ignore
    description="Store a fact in FTS memory. Content is stored as text and persists across sessions. Use 'region' to separate memories by project — auto-detected from .fts_mem/config.json, FTS_MEM_REGION env var, or working directory name."
)
def remember(
    content: str,
    fact_type: str = "default",
    region: str | None = None,
    use_distiller: bool = False,
) -> str:  # type: ignore
    """Store a long-term memory entry.

    When ``use_distiller`` is True, an LLM breaks the text into multiple
    distinct facts before storing.
    """
    mem = _memory()
    effective_region = _region(region)
    results = mem.remember(
        content, fact_type, effective_region, use_distiller=use_distiller
    )
    if not results:
        return json.dumps({"stored": False, "reason": "duplicate"})
    items = [
        {"glyph_id": r.glyph_id, "fact_type": r.fact_type} for r in results
    ]
    return json.dumps(
        {
            "stored": True,
            "count": len(results),
            "region": effective_region,
            "facts": items,
            "content_preview": content[:200],
        },
    )


# ── Tool: distill ──────────────────────────────────────


@mcp.tool(  # type: ignore
    description="Run the LLM-powered distiller on raw text to extract structured facts. Returns a list of distilled facts."
)
def distill(
    text: str, use_distiller: bool = False, fact_type: str = "llm_distilled"
) -> str:  # type: ignore
    """Distill raw text into structured memory facts via LLM.

    When ``use_distiller`` is True and an OpenAI-compatible endpoint is configured,
    the text is sent to the LLM for knowledge extraction. Otherwise returns
    a single pass-through fact.
    """
    d = Distiller()
    if use_distiller and not d.enabled:
        return json.dumps(
            {"error": "LLM distiller requires OPENAI_BASE_URL and OPENAI_API_KEY", "facts": [{"content": text, "fact_type": "distilled"}]}
        )
    facts = d.distill(text)
    out = [{"content": f.content, "fact_type": f.fact_type} for f in facts]
    return json.dumps({"count": len(out), "facts": out}, indent=2)


# ── Tool: recall ──────────────────────────────────────


@mcp.tool(  # type: ignore
    description="Retrieve the most similar stored facts to query using SQLite FTS5 full-text search with hybrid BM25 ranking. Searches within the current project region by default. Use 'region' to search a different project's memories."
)
def recall(query: str, top_k: int = 3, region: str | None = None) -> str:  # type: ignore
    """Find facts matching the query text using FTS5 full-text search.

    Results are ranked by hybrid scoring: BM25 text relevance
    combined with Hebbian magnitude boost and temporal recency.
    """
    mem = _memory()
    hits = mem.recall(query, top_k, _region(region))
    out = []
    for h in hits:
        out.append(
            {
                "glyph_id": h.glyph_id,
                "content": h.content,
                "fact_type": h.fact_type,
                "region": h.region,
                "similarity": round(h.similarity, 4),
                "magnitude": h.magnitude,
                "access_count": h.access_count,
            }
        )
    return json.dumps({"results": out, "total": len(out)}, indent=2)


# ── Tool: forget ──────────────────────────────────────


@mcp.tool(description="Remove a stored fact by its glyph_id.")  # type: ignore
def forget(glyph_id: str) -> str:  # type: ignore
    """Delete a specific fact from FTS memory."""
    mem = _memory()
    ok = mem.forget(glyph_id)
    return json.dumps({"forgotten": bool(ok)})


# ── Tool: decay ───────────────────────────────────────


@mcp.tool(  # type: ignore
    description="Apply temporal forgetting to all glyphs. Unaccessed facts below threshold are pruned."
)
def decay(decay_rate: float = 0.05, threshold: float = 0.15) -> str:  # type: ignore
    """Forget or decay stored memory on a forgetting curve."""
    mem = _memory()
    mem.decay(threshold=threshold)
    return json.dumps({"decayed": True, "stats": mem.stats()})


# ── Tool: stats ───────────────────────────────────────


@mcp.tool(  # type: ignore
    description="Return current memory statistics (dimensions, regions, glyphs, facts)."
)
def stats() -> str:
    """Return FTS memory statistics."""
    return json.dumps(_memory().stats(), indent=2)


# ── Tool: list_facts ──────────────────────────────────


@mcp.tool(  # type: ignore
    description="List all stored facts with their metadata. By default shows facts from the current project region. Use 'region' to list facts from a different project."
)
def list_facts(region: str | None = None, max_items: int = 50) -> str:  # type: ignore
    """List every stored fact (optionally scoped to region)."""
    return json.dumps(_memory().list_facts(_region(region), max_items), indent=2)


# ── Tool: list_regions ────────────────────────────────


@mcp.tool(  # type: ignore
    description="List all available regions (project namespaces) in memory. Use this to discover what projects have stored memories."
)
def list_regions() -> str:  # type: ignore
    """List every region that has stored facts."""
    return json.dumps(_memory().storage.get_regions(), indent=2)


# ── Tool: current_region ──────────────────────────────


@mcp.tool(  # type: ignore
    description="Show the current auto-detected region (project namespace). Returns the region name and the source of detection (env var, config file, or cwd)."
)
def current_region() -> str:  # type: ignore
    """Return the current region and how it was determined."""
    import os as _os  # type: ignore
    import pathlib as _pl  # type: ignore

    env_region = _os.environ.get("FTS_MEM_REGION") or _os.environ.get(
        "HOLO_MEM_REGION"
    )
    if env_region:
        source = "FTS_MEM_REGION env var" if os.environ.get("FTS_MEM_REGION") else "HOLO_MEM_REGION env var (legacy)"
        return json.dumps({"region": env_region, "source": source}, indent=2)

    start = _pl.Path(_os.getcwd()).resolve()
    for ancestor in [start] + list(start.parents):
        config_path = ancestor / ".fts_mem" / "config.json"
        if config_path.is_file():
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                region = cfg.get("region")
                if region:
                    return json.dumps({"region": region, "source": str(config_path)}, indent=2)
            except (json.JSONDecodeError, OSError):
                continue

    detected = start.name or "default"
    return json.dumps({"region": detected, "source": f"cwd basename: {start}"}, indent=2)


# ── Entry point ───────────────────────────────────────


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
