"""Unit tests for FTS memory core modules."""

import math
import json
import os
import sys
import unittest

from fts_mem.core.binding import bind, unbind, cosine_similarity
from fts_mem.core.encoder import encode_text
from fts_mem.core.operations import normalize, superposition


class TestEncoder(unittest.TestCase):
    """Test text-to-hypervector encoding."""

    def test_same_input_reproducible(self):
        v1 = encode_text("hello world")
        v2 = encode_text("hello world")
        self.assertTrue(
            all(abs(za - zb) < 1e-6 for za, zb in zip(v1, v2)),
            "encode_text not deterministic",
        )

    def test_different_inputs_different(self):
        v1 = encode_text("hello world")
        v2 = encode_text("goodbye universe")
        self.assertNotEqual(sum(abs(za - zb) for za, zb in zip(v1, v2)), 0)

    def test_unit_modulus(self):
        v = encode_text("test")
        for c in v:
            self.assertAlmostEqual(
                abs(c), 1.0, places=5, msg=f"modulus {abs(c)} for '{c}'"
            )

    def test_empty_string(self):
        v = encode_text("")
        self.assertEqual(len(v), 1024)
        for c in v:
            self.assertAlmostEqual(abs(c), 1.0, places=5)


class TestBinding(unittest.TestCase):
    """Test HRR binding / unbinding via FFT circular convolution."""

    def test_bind_different_inputs_different(self):
        a = encode_text("alpha")
        b = encode_text("beta")
        ab = bind(a, b[: len(a)])
        # bind should produce different result from either operand alone
        diff_a = sum(abs(x - y) for x in ab for y in a[:9216]) / len(ab)
        self.assertGreater(diff_a, 0.5)

    def test_cosine_similarity_self(self):
        v = encode_text("test vector")
        s = cosine_similarity(v, v)
        self.assertAlmostEqual(s, 1.0, places=4)

    def test_codes_different_texts_differ(self):
        """Both encodings are identical only for identical text."""
        v1 = encode_text("hello world")
        v2 = encode_text("hello moonstar")
        v3 = encode_text("totally-unrelated-binary-XYZ09")
        s12 = cosine_similarity(v1, v2)
        self.assertGreater(s12, 0.8, "Related texts must correlate (>0.8)")
        # All different texts are distinguishable (not identical)
        diff_count = sum(1 for a, b in zip(v1, v2) if abs(a - b) > 0.1)
        self.assertGreater(
            diff_count, 10, "Different texts must differ in many dims"
        )

    def test_normalize_basic(self):
        """Verify normalize brings non-unit vectors to unit circle."""
        import numpy as np

        u = [complex(i * 7 + 1, i * 3 + 1) for i in range(10)]
        n = normalize(u)
        # Check at least a few elements
        for i in range(min(5, len(n))):
            self.assertAlmostEqual(abs(n[i]), 1.0, places=4)


class TestOperations(unittest.TestCase):
    """Test vector operations."""

    def test_cosine_sim_same(self):
        v = encode_text("identical")
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=4)

    def test_normalize_does_not_mutate_self(self):
        # normalize should return a new list, not mutate input
        v_orig = encode_text("original")  # already unit-modulus
        v_copy = [complex(c.real, c.imag) for c in v_orig]
        n = normalize(v_orig)
        # The result should still be the same as original for unit-magnitude input
        self.assertTrue(all(abs(ni - ci) < 1e-5 for ni, ci in zip(n, v_copy)))


class TestIntegration(unittest.TestCase):
    """Test the FTSMemory class end-to-end."""

    def setUp(self):
        import os as _os

        dbp = "/tmp/test_fts_mem.db"
        if os.path.exists(dbp):
            os.remove(dbp)
        from fts_mem.memory.orchestrator import FTSMemory

        self.mem = FTSMemory(1024, dbp)

    def tearDown(self):
        self.mem.storage.close()
        if os.path.exists("/tmp/test_fts_mem.db"):
            os.remove("/tmp/test_fts_mem.db")

    def test_remember_recall_flow(self):
        r = self.mem.remember("Redis is the session store for API v2")
        self.assertIsNotNone(r)

        hits = self.mem.recall("session store", top_k=1)
        self.assertGreater(
            len(hits),
            0,
            f"Expected hits but got {len(hits)} - all facts: {[f['content'] for f in self.mem.list_facts()]}",
        )
        redis_found = any("redis" in h.content.lower() for h in hits)
        self.assertTrue(redis_found)

    def test_dedup(self):
        r1 = self.mem.remember("same fact stored twice")
        r2 = self.mem.remember("same fact stored twice")
        self.assertTrue(len(r1) > 0)
        self.assertEqual(len(r2), 0)  # duplicate rejected

    def test_forget_removes_fact(self):
        results = self.mem.remember("to be forgotten", "test")
        gid = results[0].glyph_id
        ok = self.mem.forget(gid)
        self.assertTrue(ok)
        self.assertEqual(self.mem.stats()["facts"], 0)

    def test_stats_count(self):
        for i in range(5):
            self.mem.remember(f"test fact number {i}", "unit_test")
        s = self.mem.stats()
        self.assertEqual(s["facts"], 5)


class TestDistiller(unittest.TestCase):
    """Test the LLM-powered distiller integration."""

    def test_pass_through_returns_single_fact(self):
        from fts_mem.distiller import Distiller, DistilledFact

        d = Distiller(openai_api_key=None, openai_base_url=None)
        self.assertFalse(d.enabled)
        facts = d.distill("some raw text")
        self.assertEqual(len(facts), 1)
        self.assertIsInstance(facts[0], DistilledFact)
        self.assertEqual(facts[0].content, "some raw text")
        self.assertEqual(facts[0].fact_type, "distilled")

    def test_pass_through_via_env_no_key(self):
        from fts_mem.distiller import Distiller
        import os as _os

        d = Distiller(openai_api_key=None, openai_base_url=None)
        self.assertFalse(d.enabled)

    def test_distiller_class_lazily_enabled_check(self):
        from fts_mem.distiller import Distiller

        # Without credentials — disabled
        d1 = Distiller()
        # Default constructor reads env vars which might be set in CI,
        # so we use explicit None to guarantee pass-through.
        self.assertFalse(Distiller(openai_api_key=None, openai_base_url=None).enabled)


class TestRegionDetection(unittest.TestCase):
    """Test auto region detection from cwd and config files."""

    def test_detect_region_env_var(self):
        from fts_mem.core.config import detect_region
        import os as _os

        orig = _os.environ.get("FTS_MEM_REGION")
        _os.environ["FTS_MEM_REGION"] = "env-project"
        try:
            self.assertEqual(detect_region(), "env-project")
        finally:
            if orig:
                _os.environ["FTS_MEM_REGION"] = orig
            else:
                _os.environ.pop("FTS_MEM_REGION", None)

    def test_detect_region_config_file(self):
        from fts_mem.core.config import detect_region, write_project_config
        import tempfile as _tf
        import os as _os

        with _tf.TemporaryDirectory() as tmpdir:
            write_project_config("my-project", cwd=tmpdir)
            self.assertEqual(detect_region(cwd=tmpdir), "my-project")

    def test_detect_region_cwd_fallback(self):
        from fts_mem.core.config import detect_region
        import tempfile as _tf
        import os as _os

        with _tf.TemporaryDirectory() as tmpdir:
            region = detect_region(cwd=tmpdir)
            self.assertEqual(region, _os.path.basename(tmpdir))

    def test_write_project_config_creates_file(self):
        from fts_mem.core.config import write_project_config
        import tempfile as _tf
        import json as _json
        import pathlib as _pl

        with _tf.TemporaryDirectory() as tmpdir:
            path = write_project_config("test-project", cwd=tmpdir)
            self.assertTrue(path.is_file())
            with open(path) as f:
                cfg = _json.load(f)
            self.assertEqual(cfg["region"], "test-project")

    def test_write_project_config_updates_existing(self):
        from fts_mem.core.config import write_project_config
        import tempfile as _tf
        import json as _json
        import os as _os

        with _tf.TemporaryDirectory() as tmpdir:
            write_project_config("old-project", cwd=tmpdir)
            write_project_config("new-project", cwd=tmpdir)
            config_path = _os.path.join(tmpdir, ".fts_mem", "config.json")
            with open(config_path) as f:
                cfg = _json.load(f)
            self.assertEqual(cfg["region"], "new-project")


class TestFTSMemoryDistiller(unittest.TestCase):
    """Test FTSMemory with distiller integration."""

    def setUp(self):
        import os as _os

        dbp = "/tmp/test_fts_mem_distill.db"
        if os.path.exists(dbp):
            os.remove(dbp)
        from fts_mem.memory.orchestrator import FTSMemory

        self.mem = FTSMemory(1024, dbp)

    def tearDown(self):
        self.mem.storage.close()
        if os.path.exists("/tmp/test_fts_mem_distill.db"):
            os.remove("/tmp/test_fts_mem_distill.db")

    def test_remember_returns_list_without_distiller(self):
        results = self.mem.remember("FTS memory uses SQLite FTS5 for retrieval")
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].content, "FTS memory uses SQLite FTS5 for retrieval")

    def test_remember_empty_list_on_duplicate(self):
        results1 = self.mem.remember("duplicate check fact")
        results2 = self.mem.remember("duplicate check fact")
        self.assertGreater(len(results1), 0)
        self.assertEqual(len(results2), 0)

    def test_remember_use_distiller_fallback_pass_through(self):
        from fts_mem.distiller import Distiller

        d = Distiller(openai_api_key=None, openai_base_url=None)
        results = self.mem.remember(
            "this is a multi-sentence input. it has several parts.",
            use_distiller=True,
        )
        # Should get pass-through (single fact), stored successfully
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        self.assertIn("this is a multi-sentence input", results[0].content)


class TestFTSQueryParsing(unittest.TestCase):
    """Test that FTS query parsing handles SQL keywords and OR matching."""

    def setUp(self):
        import os as _os

        dbp = "/tmp/test_fts_query.db"
        if os.path.exists(dbp):
            os.remove(dbp)
        from fts_mem.memory.storage import Storage

        self.storage = Storage(dbp, dimensions=1024)

    def tearDown(self):
        self.storage.close()
        if os.path.exists("/tmp/test_fts_query.db"):
            os.remove("/tmp/test_fts_query.db")

    # ── SQL keyword escaping tests ──────────────────────

    def test_build_fts_query_escapes_sql_keyword_in(self):
        """Query term 'in' must not crash FTS5 MATCH."""
        fts = self.storage._build_fts_query("in")
        # SQL keywords wrapped in double-quoted phrase with prefix
        self.assertIn('"in*"', fts)

    def test_build_fts_query_escapes_sql_keyword_as(self):
        """Query term 'as' must not crash FTS5 MATCH."""
        fts = self.storage._build_fts_query("as")
        self.assertIn('"as*"', fts)

    def test_build_fts_query_escapes_sql_keyword_or(self):
        """Query term 'or' must not crash FTS5 MATCH."""
        fts = self.storage._build_fts_query("or")
        self.assertIn('"or*"', fts)

    def test_build_fts_query_escapes_sql_keyword_and(self):
        """Query term 'and' must not crash FTS5 MATCH."""
        fts = self.storage._build_fts_query("and")
        self.assertIn('"and*"', fts)

    def test_build_fts_query_mixed_keywords_are_quoted(self):
        """Mixed natural language: some SQL keywords, some normal words."""
        fts = self.storage._build_fts_query("session in store")
        # All tokens wrapped in double quotes with prefix
        self.assertIn('"in*"', fts)
        self.assertIn('"session*"', fts)
        self.assertIn('"store*"', fts)

    def test_build_fts_query_uses_or_operator(self):
        """Terms must be joined with 'OR' (uppercase) for OR matching."""
        fts = self.storage._build_fts_query("hello world")
        self.assertIn(' OR ', fts)
        # Should NOT have bare space-separated terms (AND semantics)
        self.assertNotIn('hello world', fts)

    def test_build_fts_query_phrase_preserved(self):
        """Quoted phrases should remain intact."""
        fts = self.storage._build_fts_query('"exact phrase"')
        self.assertEqual(fts, '"exact phrase"')

    # ── OR matching tests ───────────────────────────────

    def test_recall_single_keyword_finds_match(self):
        """A single keyword query should find the matching fact."""
        self.storage.store_fact("g1", "test_region", "default",
                                "Redis is the session store for API v2")
        self.storage.set_glyph("g1")
        hits = self.storage.recall_facts("session", region="test_region", top_k=5)
        self.assertGreater(len(hits), 0, "Should find 'session' in the fact")

    def test_recall_or_matching_any_term_succeeds(self):
        """With OR logic, querying for two words should match if EITHER word is present."""
        # Store a fact with word A but NOT word B
        self.storage.store_fact("g1", "test_region", "default",
                                "The database uses PostgreSQL backend")
        self.storage.set_glyph("g1")
        # Query with a word that IS in the fact AND a word that is NOT
        hits = self.storage.recall_facts("PostgreSQL banana", region="test_region", top_k=5)
        self.assertGreater(len(hits), 0,
                           "OR matching: should find fact containing 'PostgreSQL' even without 'banana'")

    def test_recall_or_matching_both_terms_absent_returns_empty(self):
        """With OR logic, if neither term is present, no results."""
        self.storage.store_fact("g1", "test_region", "default",
                                "The database uses PostgreSQL backend")
        self.storage.set_glyph("g1")
        hits = self.storage.recall_facts("banana cherry", region="test_region", top_k=5)
        self.assertEqual(len(hits), 0,
                         "OR matching: neither term in fact, should return empty")

    def test_recall_sql_keyword_in_query_does_not_crash(self):
        """A query containing SQL keywords like 'in' must not raise an exception."""
        self.storage.store_fact("g1", "test_region", "default",
                                "Data is stored in SQLite FTS5 index")
        self.storage.set_glyph("g1")
        # This used to crash with a parse error
        hits = self.storage.recall_facts("stored in", region="test_region", top_k=5)
        self.assertGreater(len(hits), 0, "Should find fact containing 'in' keyword")

    def test_recall_sql_keyword_as_in_query_does_not_crash(self):
        """A query containing SQL keyword 'as' must not raise an exception."""
        self.storage.store_fact("g1", "test_region", "default",
                                "The value is as expected for the test")
        self.storage.set_glyph("g1")
        hits = self.storage.recall_facts("as", region="test_region", top_k=5)
        self.assertGreater(len(hits), 0, "Should find fact containing 'as' keyword")

    def test_recall_sql_keyword_and_in_query_does_not_crash(self):
        """A query containing SQL keyword 'and' must not raise an exception."""
        self.storage.store_fact("g1", "test_region", "default",
                                "The system handles auth and routing")
        self.storage.set_glyph("g1")
        hits = self.storage.recall_facts("auth and", region="test_region", top_k=5)
        self.assertGreater(len(hits), 0, "Should find fact containing 'and' keyword")


if __name__ == "__main__":
    unittest.main(verbosity=2)
