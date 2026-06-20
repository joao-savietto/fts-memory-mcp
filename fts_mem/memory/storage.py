"""SQLite-backed persistence for FTS memory.

Replaced hypervector BLOB storage with SQLite FTS5 full-text search.
Facts are indexed by content and retrieved via BM25 ranking combined
with Hebbian magnitude boost and temporal recency bias.

Schema:
    facts       — raw fact data (glyph_id, region, fact_type, content)
    facts_fts   — FTS5 virtual table synced via triggers from facts
    glyphs      — magnitude, timestamps, access counters (no vectors)
    regions     — project namespaces
"""

from __future__ import annotations

import math
import re
import sqlite3
import time as _t


class Storage:
    """SQLite persistence layer with FTS5 full-text search."""

    def __init__(self, db_path: str, dimensions: int):
        import os as _os

        d = _os.path.dirname(db_path)
        if d:
            _os.makedirs(d, exist_ok=True)
        self.db_path = db_path
        self.dimensions = dimensions  # kept for API compat; not used with FTS5
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self):
        """Create tables including an FTS5 virtual table with trigger-based sync."""
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (
                glyph_id  TEXT PRIMARY KEY,
                region    TEXT NOT NULL,
                fact_type TEXT DEFAULT 'default',
                content   TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_facts_region ON facts(region);

            -- FTS5 virtual table with manual trigger-based sync.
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
        self.conn.commit()

    # ── CRUD ────────────────────────────────────────────────

    def fact_exists(self, gid: str) -> bool:
        return (
            self.conn.execute(
                "SELECT 1 FROM facts WHERE glyph_id=?", (gid,)
            ).fetchone()
            is not None
        )

    def store_fact(self, gid, region, fact_type, content):
        """Insert a fact. FTS5 index updates automatically via trigger."""
        now = _t.time()
        self.conn.execute(
            "INSERT INTO facts VALUES (?,?,?,?,?)",
            (gid, region, fact_type, content, now),
        )
        self.conn.commit()

    def set_glyph(self, gid, key_vec=None, bound_vec=None, magnitude=None):
        """Store glyph metadata. *key_vec* and *bound_vec* accepted for
        backward compatibility but ignored — vectors are no longer stored."""
        now = _t.time()
        self.conn.execute(
            """INSERT OR REPLACE INTO glyphs
               (glyph_id, magnitude, created_at, last_accessed)
               VALUES (?, ?, ?, ?)""",
            (gid, magnitude or 1.0, now, now),
        )
        self.conn.commit()

    def set_glyph_magnitude(self, gid, mag):
        self.conn.execute(
            "UPDATE glyphs SET magnitude=?, last_accessed=? WHERE glyph_id=?",
            (mag, _t.time(), gid),
        )
        self.conn.commit()

    def lookup_fact(self, gid):
        row = self.conn.execute(
            "SELECT content, fact_type FROM facts WHERE glyph_id=?", (gid,)
        ).fetchone()
        return {"content": row[0], "fact_type": row[1]} if row else None

    # ── listing ─────────────────────────────────────────────

    def list_all_facts(self):
        rows = self.conn.execute(
            """
            SELECT f.glyph_id, f.region, f.fact_type, f.content,
                   g.magnitude, g.access_count, g.created_at, g.last_accessed
            FROM facts f JOIN glyphs g ON f.glyph_id=g.glyph_id
            ORDER BY g.last_accessed DESC"""
        ).fetchall()
        return [
            {
                "glyph_id": r[0],
                "region": r[1],
                "fact_type": r[2],
                "content": r[3],
                "magnitude": r[4],
                "access_count": r[5],
                "created_at": r[6],
                "last_accessed": r[7],
            }
            for r in rows
        ]

    # ── FTS5 recall ────────────────────────────────────────

    def _build_fts_query(self, query: str) -> str:
        """Convert a free-text query into an FTS5 MATCH expression.

        Each word is treated as a prefix match (appends *) so that
        'session' matches 'sessions'.  Phrases in quotes are kept
        intact for exact phrase matching.

        All bare tokens are wrapped in double-quoted phrases to prevent
        SQL keyword conflicts (e.g. 'in', 'as', 'or', 'and' are FTS5
        boolean operators when unquoted).  Terms are joined with OR so
        that any matching term produces a hit — not ALL terms.
        """
        # Split on quoted phrases and bare words
        # e.g., "session store" -> ["session", "store"]
        #       "exact phrase" -> ["\"exact phrase\""]
        tokens = re.findall(r'"[^"]*"|\S+', query)
        fts_tokens = []
        for token in tokens:
            if token.startswith('"') and token.endswith('"'):
                # Quoted phrase — keep as-is (exact match)
                fts_tokens.append(token)
            else:
                # Skip bare asterisks — they are FTS5 wildcard operators
                # that cause parse errors when combined with other terms.
                if token == '*' or token.startswith('**'):
                    continue
                # Bare word — wrap in double-quoted phrase with prefix
                # match so "session*" matches 'sessions', 'sessioned', etc.
                # Double quotes prevent FTS5 from interpreting tokens like
                # "in", "as", "or", "and" as boolean operators.
                fts_tokens.append(f'"{token}*"')
        # FTS5 boolean operators are CASE-SENSITIVE — must be uppercase
        return " OR ".join(fts_tokens)

    def recall_facts(self, query: str, region: str | None = None, top_k: int = 100):
        """Search facts using FTS5 BM25 ranking with hybrid scoring.

        Hybrid score = |fts_rank| + magnitude_boost + recency_bonus

        Args:
            query: Free-text search query (tokenized by FTS5).
            region: If set, only search facts in this region.
            top_k: Maximum number of results to return.

        Returns:
            List of dicts with fact data and a ``score`` key.
        """
        now = _t.time()

        # Build FTS5 MATCH expression with prefix matching
        fts_match = self._build_fts_query(query)

        # Build WHERE clause: region filter (if any) + FTS5 MATCH
        if region:
            where_clause = "WHERE f.region = ? AND facts_fts MATCH ?"
            params: list = [region, fts_match]
        else:
            where_clause = "WHERE facts_fts MATCH ?"
            params = [fts_match]

        # FTS5 query — join facts with FTS5 table via rowid, filter by region
        sql = f"""
            SELECT f.glyph_id, f.region, f.fact_type, f.content,
                   g.magnitude, g.access_count, f.created_at,
                   g.last_accessed, rank
            FROM facts f
            JOIN glyphs g ON f.glyph_id = g.glyph_id
            JOIN facts_fts ft ON ft.rowid = f.rowid
            {where_clause}
            ORDER BY rank ASC, f.glyph_id
            LIMIT ?
        """
        params.append(top_k)

        rows = self.conn.execute(sql, params).fetchall()

        results = []
        for r in rows:
            glyph_id, fact_region, fact_type, content, magnitude, \
                access_count, created_at, last_accessed, fts_rank = r

            # ── Hybrid scoring ───────────────────────────
            # FTS5 rank is negative; more negative = better match.
            # |rank| gives a positive relevance signal.
            base_score = abs(fts_rank) if fts_rank else 0.0

            # Magnitude boost: Hebbian reinforcement adds to visibility
            magnitude_boost = (magnitude - 1.0) * 2.0

            # Recency bonus: log-scaled based on hours since last access
            hours_since = (now - last_accessed) / 3600.0
            recency_bonus = max(0.0, math.log(hours_since + 2.718)) * 0.3

            total_score = base_score + magnitude_boost + recency_bonus

            self.update_access(glyph_id)

            results.append({
                "glyph_id": glyph_id,
                "region": fact_region,
                "fact_type": fact_type,
                "content": content,
                "magnitude": magnitude,
                "access_count": access_count,
                "created_at": created_at,
                "last_accessed": last_accessed,
                "score": total_score,
            })

        # Sort by descending score (best match first)
        results.sort(key=lambda x: -x["score"])
        return results

    # ── forget / region helpers ────────────────────────────

    def forget(self, gid) -> bool:
        c = self.conn.execute("DELETE FROM facts WHERE glyph_id=?", (gid,))
        if c.rowcount > 0:
            self.conn.execute("DELETE FROM glyphs WHERE glyph_id=?", (gid,))
            self.conn.commit()
        return c.rowcount > 0

    def record_region(self, name):
        now = _t.time()
        if not self.get_regions():
            self.conn.execute(
                "INSERT INTO regions VALUES (?, NULL, ?)", (name, now)
            )
            self.conn.commit()

    def get_regions(self) -> list[str]:
        return [
            r[0]
            for r in self.conn.execute("SELECT name FROM regions").fetchall()
        ]

    def update_access(self, gid):
        self.conn.execute(
            "UPDATE glyphs SET last_accessed=?, access_count=access_count+1 WHERE glyph_id=?",
            (_t.time(), gid),
        )
        self.conn.commit()

    def get_stats(self) -> dict:
        return {
            "dimensions": self.dimensions,
            "regions": len(self.get_regions()),
            "glyphs": self.conn.execute(
                "SELECT COUNT(*) FROM glyphs"
            ).fetchone()[0],
            "facts": self.conn.execute(
                "SELECT COUNT(*) FROM facts"
            ).fetchone()[0],
        }

    def close(self):
        self.conn.close()
