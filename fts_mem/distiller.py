"""Distiller — LLM-powered knowledge extraction.

Uses an OpenAI-compatible API to distill raw text into structured
memory entries (concise, general-purpose facts).  The distilled facts are
then stored in FTS memory by the :class:`~fts_mem.memory.orchestrator.FTSMemory`
orchestrator.

Structured output is used via :data:`json_schema_response_format` so that
types and content are validated by the server (e.g. GPT-4o, Claude Sonnet).

If no LLM endpoint is configured, ``distill()`` simply returns the input
unchanged (pass-through mode).
"""

from __future__ import annotations


import json
import os as _os
from dataclasses import dataclass

try:
    from pydantic import BaseModel, Field

    class _FactItem(BaseModel):
        content: str = Field(description="The distilled fact text")
        fact_type: str = Field(
            default="general",
            description='Classification: bug, architecture, decision, reference, process, knowledge, or other type',
        )

    # Build the JSON schema once — works for OpenAI and LM Studio.
    _fact_schema = _FactItem.model_json_schema()
    json_schema_response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "distinct_facts",
            "schema": {
                "type": "object",
                "properties": {
                    "facts": {
                        "type": "array",
                        "items": _fact_schema,
                        "minItems": 1,
                    }
                },
                "required": ["facts"],
            },
        },
    }

except ImportError:
    json_schema_response_format = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DistilledFact:
    """A single fact produced by the distiller."""

    content: str
    fact_type: str  # e.g. "bug", "architecture", "decision", "knowledge"


# ── Prompts ─────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a memory assistant.  Break the user's input text into distinct, \
concise, standalone facts that could be useful later.

Rules:
- Each fact must be its own sentence or two — no compound sentences joined by "and".
- Use neutral third-person phrasing (avoid names like I/we unless essential).
- General-purpose preferred over hyper-specific details.
- Output MUST be a JSON object with a single key "facts" containing an \
array of objects, each with "content" and "fact_type" fields.

"""

USER_TEMPLATE = """\
Distill the following text into structured facts:

{text}

Only reply with valid JSON matching this schema. No markdown, no extra text.
"""


# ── Distiller class ─────────────────────────────────────

class Distiller:
    """Distill raw text into structured memory entries via an LLM.

    Requires ``OPENAI_API_KEY`` (and optionally ``OPENAI_BASE_URL``,
    ``OPENAI_MODEL``) environment variables.  Falls back to pass-through
    when these are absent or the server rejects structured output.
    """

    def __init__(
        self,
        openai_base_url: str | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
    ):
        self.base_url = (
            openai_base_url
            or _os.environ.get("OPENAI_BASE_URL")
            or _os.environ.get("FTS_MEM_OPENAI_BASE_URL")
            or _os.environ.get("HOLO_MEM_OPENAI_BASE_URL")  # legacy fallback
        )
        self.api_key = (
            openai_api_key
            or _os.environ.get("OPENAI_API_KEY")
            or _os.environ.get("FTS_MEM_OPENAI_API_KEY")
            or _os.environ.get("HOLO_MEM_OPENAI_API_KEY")  # legacy fallback
        )
        self.model = (
            openai_model
            or _os.environ.get("OPENAI_MODEL")
            or _os.environ.get("FTS_MEM_OPENAI_MODEL", "gpt-4o-mini")
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key)

    # ── internal helpers ────────────────────────────────

    def _call_llm(self, text: str) -> str | None:
        """Return the raw JSON string from the LLM or *None* on failure."""
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.base_url or None, api_key=self.api_key or None
            )

            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(text=text)},
                ],
                response_format=json_schema_response_format,
                max_tokens=512,
                temperature=0.3,
            )

            raw = completion.choices[0].message.content
            return raw if isinstance(raw, str) else None
        except Exception:
            # Fallback for backends that don't support json_schema response_format
            return self._call_raw_json(text)

    def _call_raw_json(self, text: str) -> str | None:
        """Fallback using the generic ``json_object`` response format."""
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.base_url or None, api_key=self.api_key or None
            )

            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(text=text)},
                ],
                response_format={"type": "json_object"},
                max_tokens=512,
                temperature=0.3,
            )

            raw = completion.choices[0].message.content
            return raw if isinstance(raw, str) else None
        except Exception:
            return None

    # ── public API ──────────────────────────────────────

    def distill(self, text: str) -> list[DistilledFact]:
        """Distill ``text`` into a list of structured facts.

        Returns pass-through (single-element list with original text) when \
        LLM is not configured or any step fails.
        """
        if not self.enabled:
            return [DistilledFact(content=text, fact_type="distilled")]

        # ── parse the JSON response safely ──────────────────
        raw = None
        for fetch in (self._call_llm, self._call_raw_json):
            try:
                resp = fetch(text)
            except Exception:
                continue
            if isinstance(resp, str):
                raw = resp.strip()
                break

        if not raw:
            return [DistilledFact(content=text, fact_type="distilled")]

        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return [DistilledFact(content=text, fact_type="distilled")]

        facts_list = data.get("facts") if isinstance(data, dict) else None
        if isinstance(facts_list, list) and facts_list:
            out: list[DistilledFact] = []
            for item in facts_list:
                if not isinstance(item, dict):
                    continue
                content = item.get("content", "")
                fact_type = item.get("fact_type", "general")
                if isinstance(content, str) and content.strip():
                    out.append(
                        DistilledFact(
                            content=content.strip(),
                            fact_type=str(fact_type),
                        )
                    )
            if out:
                return out

        # Total fallback: single pass-through fact
        return [DistilledFact(content=text, fact_type="distilled")]
