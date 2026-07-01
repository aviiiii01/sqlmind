"""
sqlmind.agent.generate
-------------------------
NL → SQL generation step.

Converts a natural-language question into a SQL query using the configured LLM,
with the introspected schema, semantic glossary, metric definitions, and
conversation history all injected into the system prompt.

Produces structured output: SQL + explanation + confidence score + tables/columns used.
The confidence score drives the clarification step — low confidence → ask a question
instead of guessing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from sqlmind.core.introspect import SchemaInfo
    from sqlmind.semantic.glossary import Glossary
    from sqlmind.semantic.metrics import MetricRegistry
    from sqlmind.llm.providers import LLMProvider
    from sqlmind.config import SQLAgentConfig
    from sqlmind.agent.memory import ConversationMemory

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------

@dataclass
class GeneratedQuery:
    """The output of the SQL generation step.

    Attributes
    ----------
    sql:
        The generated SQL query string. May be modified in-place by guardrails
        (e.g. ``RowLimitGuardrail`` injects a LIMIT clause).
    explanation:
        Human-readable explanation of what the query does.
    confidence:
        0.0–1.0 confidence score. Below the configured threshold triggers
        the clarification step.
    tables_used:
        Tables referenced in the query (populated by the generator).
    columns_used:
        Columns referenced in the query.
    raw_llm_response:
        The raw LLM response dict for debugging.
    """
    sql: str
    explanation: str
    confidence: float
    tables_used: list[str] = field(default_factory=list)
    columns_used: list[str] = field(default_factory=list)
    raw_llm_response: dict[str, Any] = field(default_factory=dict)

    def is_confident(self, threshold: float) -> bool:
        return self.confidence >= threshold

    def __repr__(self) -> str:
        return f"GeneratedQuery(confidence={self.confidence:.2f}, sql={self.sql[:80]!r})"


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_TEMPLATE = """\
You are an expert SQL query generator. Your job is to convert natural-language questions into correct, efficient SQL queries.

{config_prefix}

## Rules
1. Generate ONLY SELECT queries — never INSERT, UPDATE, DELETE, DROP, or any mutating statement.
2. Always use table and column names exactly as they appear in the schema below.
3. If you are not sure which table or column to use, set confidence below 0.5.
4. Return ONLY valid JSON matching the required output format.
5. Do not include markdown fences or any text outside the JSON object.

{schema_section}

{glossary_section}

{metrics_section}

{history_section}

## Required Output Format
Return a JSON object with these exact keys:
{{
  "sql": "<the SQL query>",
  "explanation": "<plain English explanation of what the query does>",
  "confidence": <float 0.0 to 1.0>,
  "tables_used": ["<table1>", "<table2>"],
  "columns_used": ["<col1>", "<col2>"]
}}
"""

_RETRY_PROMPT_TEMPLATE = """\
The previous SQL query failed with this error:

Error: {error}

Previous SQL:
{previous_sql}

Please generate a corrected SQL query. Return the same JSON format as before.
"""


# ---------------------------------------------------------------------------
# SQLGenerator
# ---------------------------------------------------------------------------

class SQLGenerator:
    """Generates SQL from natural language using the configured LLM.

    Parameters
    ----------
    llm:
        Any sqlmind ``LLMProvider``.
    config:
        ``SQLAgentConfig`` instance.
    schema:
        The introspected schema for the connected database.
    glossary:
        Optional semantic glossary.
    metrics:
        Optional metric registry.
    memory:
        Optional conversation memory for multi-turn context.
    """

    def __init__(
        self,
        llm: "LLMProvider",
        config: "SQLAgentConfig",
        schema: "SchemaInfo",
        glossary: Optional["Glossary"] = None,
        metrics: Optional["MetricRegistry"] = None,
        memory: Optional["ConversationMemory"] = None,
    ) -> None:
        self._llm = llm
        self._config = config
        self._schema = schema
        self._glossary = glossary
        self._metrics = metrics
        self._memory = memory

    def generate(self, question: str) -> GeneratedQuery:
        """Generate SQL for the given natural-language question.

        Parameters
        ----------
        question:
            The user's natural-language question.

        Returns
        -------
        GeneratedQuery
            Structured output with SQL, explanation, and confidence.
        """
        from sqlmind.llm.providers import LLMMessage

        system_prompt = self._build_system_prompt()
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=f"Question: {question}"),
        ]

        logger.debug("Generating SQL for: %r", question[:100])

        raw = self._llm.complete_structured(
            messages,
            schema=_GeneratedQuerySchema,
            temperature=self._config.llm_temperature,
        )

        return self._parse_response(raw)

    def regenerate_with_error(self, question: str, previous_sql: str, error: str) -> GeneratedQuery:
        """Re-generate SQL after an execution error (self-correction step)."""
        from sqlmind.llm.providers import LLMMessage

        system_prompt = self._build_system_prompt()
        retry_content = _RETRY_PROMPT_TEMPLATE.format(error=error, previous_sql=previous_sql)

        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=f"Question: {question}"),
            LLMMessage(role="user", content=retry_content),
        ]

        logger.debug("Re-generating SQL after error: %r", error[:100])

        raw = self._llm.complete_structured(
            messages,
            schema=_GeneratedQuerySchema,
            temperature=self._config.llm_temperature,
        )
        return self._parse_response(raw)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        schema_text = f"## Database Schema\n\n{self._schema.to_prompt_text()}"

        glossary_text = ""
        if self._glossary and len(self._glossary) > 0:
            glossary_text = self._glossary.to_prompt_text()

        metrics_text = ""
        if self._metrics and len(self._metrics) > 0:
            metrics_text = self._metrics.to_prompt_text()

        history_text = ""
        if self._memory and not self._memory.is_empty():
            history_text = self._memory.to_prompt_text()

        return _SYSTEM_PROMPT_TEMPLATE.format(
            config_prefix=self._config.system_prompt_prefix or "",
            schema_section=schema_text,
            glossary_section=glossary_text,
            metrics_section=metrics_text,
            history_section=history_text,
        )

    @staticmethod
    def _parse_response(raw: dict[str, Any]) -> GeneratedQuery:
        sql = str(raw.get("sql", "")).strip()
        if not sql:
            logger.warning("LLM returned empty SQL — setting confidence to 0")
            return GeneratedQuery(
                sql="",
                explanation=raw.get("explanation", "No query generated."),
                confidence=0.0,
                raw_llm_response=raw,
            )

        try:
            confidence = float(raw.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))  # clamp to [0, 1]
        except (TypeError, ValueError):
            confidence = 0.5

        return GeneratedQuery(
            sql=sql,
            explanation=str(raw.get("explanation", "")),
            confidence=confidence,
            tables_used=list(raw.get("tables_used", [])),
            columns_used=list(raw.get("columns_used", [])),
            raw_llm_response=raw,
        )


# ---------------------------------------------------------------------------
# Pydantic schema for structured output
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel, Field

    class _GeneratedQuerySchema(BaseModel):
        sql: str = Field(description="The SQL SELECT query")
        explanation: str = Field(description="Plain English explanation of the query")
        confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0.0–1.0")
        tables_used: list[str] = Field(default_factory=list)
        columns_used: list[str] = Field(default_factory=list)

except ImportError:
    _GeneratedQuerySchema = dict  # type: ignore[assignment,misc]
