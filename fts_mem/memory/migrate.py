"""Migration script — move data from old hypervector DB to new FTS5 DB.

Reads facts and glyphs from the legacy SQLite database (with BLOB vector
columns) and writes them into a fresh FTS5-enabled database that uses
full-text search for recall instead of hypervector cosine similarity.

Usage:
    python -m fts_mem.memory.migrate \
        --old ~/.holo_mem.db \
        --new ~/.fts_mem_fts.db
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys


def migrate(old_db_path: str, new_db_path: str, dimensions: int = 1024):
    """Migrate all data from *old_db_path* to a new FTS5 database at
    *new_db_path*.

    Returns ``(facts_migrated, glyphs_migrated)`` counts.
    """
    old = sqlite3.connect(old_db_path)
    old.row_factory = sqlite3.Row

    # ── Read all data from the legacy DB ───────────────────────
    facts_rows = old.execute(
        """SELECT glyph_id, region, fact_type, content, created_at
           FROM facts ORDER BY glyph_id"""
    ).fetchall()

    glyphs_rows = {}
    for row in old.execute(
        """SELECT glyph_id, magnitude, created_at, last_accessed, access_count
           FROM glyphs"""
    ).fetchall():
        glyphs_rows[row["glyph_id"]] = dict(row)

    regions = [
        r[0] for r in old.execute("SELECT name FROM regions").fetchall()
    ]

    old.close()

    # ── Create the new FTS5 database ───────────────────────────
    if os.path.exists(new_db_path):
        print(f"Warning: {new_db_path} already exists — overwriting.")
        os.remove(new_db_path)

    new = sqlite3.connect(new_db_path)
    new.execute("PRAGMA journal_mode=WAL")
    new.executescript(
        """
        CREATE TABLE IF NOT EXISTS facts (
            glyph_id  TEXT PRIMARY KEY,
            region    TEXT NOT NULL,
            fact_type TEXT DEFAULT 'default',
            content   TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_facts_region ON facts(region);

        -- FTS5 virtual table with trigger-based sync.
        -- Uses BM25 ranking by default.
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
            content
        );

        -- Triggers to keep FTS5 in sync with facts table.
        CREATE TRIGGER IF NOT EXISTS fts_facts_ai AFTER INSERT ON facts BEGIN
            INSERT INTO facts_fts(rowid, content) VALUES (new.rowid, new.content);
        END;

        CREATE TRIGGER IF NOT EXISTS fts_facts_ad AFTER DELETE ON facts BEGIN
            DELETE FROM facts_fts WHERE rowid = old.rowid;
        END;

        CREATE TRIGGER IF NOT EXISTS fts_facts_au AFTER UPDATE ON facts BEGIN
            DELETE FROM facts_fts WHERE rowid = old.rowid;
            INSERT INTO facts_fts(rowid, content) VALUES (new.rowid, new.content);
        END;

        CREATE TABLE IF NOT EXISTS glyphs (
            glyph_id     TEXT PRIMARY KEY REFERENCES facts(glyph_id),
            magnitude    REAL DEFAULT 1.0,
            created_at   REAL NOT NULL,
            last_accessed REAL NOT NULL,
            access_count INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS regions (
            name  TEXT PRIMARY KEY,
            substrate_data BLOB,
            created_at REAL NOT NULL
        );
        """
    )
    new.commit()

    # ── Copy data ──────────────────────────────────────────────
    facts_migrated = 0
    for f in facts_rows:
        gid = f["glyph_id"]
        g = glyphs_rows.get(gid, {})
        now = f["created_at"] or _now_epoch()

        new.execute(
            "INSERT INTO facts VALUES (?,?,?,?,?)",
            (gid, f["region"], f["fact_type"], f["content"], now),
        )
        new.execute(
            "INSERT OR REPLACE INTO glyphs VALUES (?,?,?,?,?)",
            (
                gid,
                g.get("magnitude", 1.0),
                g.get("created_at", now),
                g.get("last_accessed", now),
                g.get("access_count", 0),
            ),
        )
        facts_migrated += 1

    for name in regions:
        now = _now_epoch()
        if not new.execute("SELECT 1 FROM regions WHERE name=?", (name,)).fetchone():
            new.execute(
                "INSERT INTO regions VALUES (?, NULL, ?)", (name, now)
            )

    new.commit()
    new.close()

    return facts_migrated, len(glyphs_rows)


def _now_epoch() -> float:
    import time as _time

    return _time.time()


def main():
    parser = argparse.ArgumentParser(
        description="Migrate memory from legacy hypervector DB to FTS5 DB"
    )
    parser.add_argument(
        "--old",
        default=os.path.expanduser("~/.holo_mem.db"),
        help="Path to the legacy SQLite database (default: ~/.holo_mem.db)",
    )
    parser.add_argument(
        "--new",
        default=os.path.expanduser("~/.fts_mem_fts.db"),
        help="Path for the new FTS5 database (default: ~/.fts_mem_fts.db)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.old):
        print(f"Error: old database not found: {args.old}")
        sys.exit(1)

    print(f"Reading legacy database: {args.old}")
    facts_count, glyphs_count = migrate(args.old, args.new)
    print(f"Migrated {facts_count} facts and {glyphs_count} glyphs.")
    print(f"New FTS5 database created: {args.new}")
    print()
    print("Next steps:")
    print(f"  1. Verify the new DB works with recall before switching over")
    print(f"  2. Update FTS_MEM_DB env var or config to point to: {args.new}")
    print(f"  3. Once verified, you can delete the old DB: rm {args.old}")


if __name__ == "__main__":
    main()
