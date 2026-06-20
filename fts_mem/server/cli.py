"""Command-line interface for FTS memory.

Usage:
    python -m fts_mem.cli remember "The session token expires in 24h" --type bug_fix
    python -m fts_mem.cli recall "session token lifetime"
    python -m fts_mem.cli forget <glyph_id>
    python -m fts_mem.cli stats
    python -m fts_mem.cli list
    python -m fts_mem.cli distill "Here is a long text to extract facts from" --distill
"""

from __future__ import annotations

import argparse
import json
import sys


def _cli(args, _parent_parser=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    # remember
    p_remember = sub.add_parser("remember", help="Store a new fact")
    p_remember.add_argument("content", help="The text to store")
    p_remember.add_argument("--type", dest="fact_type", default="default")
    p_remember.add_argument("--region", default=None)
    p_remember.add_argument(
        "--distill", action="store_true", help="Use LLM to distill into multiple facts"
    )

    # recall
    p_recall = sub.add_parser("recall", help="Search for similar facts")
    p_recall.add_argument("query", help="Search query text")
    p_recall.add_argument("-k", "--top-k", type=int, default=3)
    p_recall.add_argument("--region", default=None)

    # forget
    p_forget = sub.add_parser("forget", help="Delete a fact by glyph_id")
    p_forget.add_argument("glyph_id", help="Glyph ID to remove")

    # decay
    sub.add_parser("decay", help="Apply temporal forgetting curve")

    # stats
    sub.add_parser("stats", help="Show memory statistics")

    # list
    p_list = sub.add_parser("list", help="List all stored facts")
    p_list.add_argument("--region", default=None)
    p_list.add_argument("--limit", type=int, default=50)

    # distill
    p_distill = sub.add_parser("distill", help="Distill text into structured facts via LLM")
    p_distill.add_argument("text", help="Raw text to distill")
    p_distill.add_argument(
        "--no-distill", action="store_true", dest="no_llm",
        help="Disable LLM call and use pass-through mode"
    )

    opts = parser.parse_args(args if args else ["--help"])
    return opts


def main():
    import os

    opts = _cli(sys.argv[1:])
    command = opts.command
    db_path = os.path.expanduser(
        os.environ.get("FTS_MEM_DB") or os.environ.get(
            "HOLO_MEM_DB"
        ) or "~/.fts_mem.db"
    )
    dims = int(os.environ.get("FTS_MEM_DIMENSIONS", "1024"))

    from fts_mem.memory.orchestrator import FTSMemory

    mem = FTSMemory(dimensions=dims, db_path=db_path)

    if command == "remember":
        results = mem.remember(
            opts.content,
            opts.fact_type,
            opts.region or "default",
            use_distiller=opts.distill,
        )
        if not results:
            print("Already stored (duplicate).", file=sys.stderr)
            sys.exit(1)
        print(
            json.dumps(
                {
                    "stored": True,
                    "count": len(results),
                    "facts": [
                        {"glyph_id": r.glyph_id, "fact_type": r.fact_type}
                        for r in results
                    ],
                    "region": opts.region or "default",
                },
                indent=2,
            )
        )

    elif command == "recall":
        hits = mem.recall(opts.query, opts.top_k, opts.region or "default")
        for h in hits:
            print(f"[{h.similarity:.3f}] [{h.fact_type}] {h.content}")

    elif command == "forget":
        ok = mem.forget(opts.glyph_id)
        print("ok" if ok else "not found", file=sys.stderr)
        sys.exit(0 if ok else 1)

    elif command == "decay":
        mem.decay()
        print(f"Decayed. {mem.stats()['glyphs']} glyphs remaining.")

    elif command == "stats":
        print(json.dumps(mem.stats(), indent=2))

    elif command == "list":
        facts = mem.list_facts(opts.region, opts.limit)
        for f in facts:
            print(f"[{f['fact_type']}] ({f['region']}) {f['content'][:100]}")

    elif command == "distill":
        from fts_mem.distiller import Distiller

        d = Distiller()
        use_llm = not opts.no_llm and d.enabled
        if use_llm:
            facts = d.distill(opts.text)
        else:
            facts = d.distill(opts.text)  # pass-through when no LLM configured
        for f in facts:
            print(f"[{f.fact_type}] {f.content}")

    else:
        _cli(["--help"])


if __name__ == "__main__":
    main()
