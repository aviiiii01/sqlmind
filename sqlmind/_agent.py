"""
sqlmind._agent
-----------------
The SQLAgent orchestrator — the main entry point for sqlmind.

This class wires all components together and provides:
- ``SQLAgent.as_node()`` → Shape A (single LangGraph drop-in node)
- Exposed sub-components for Shape B (individual nodes)
- A direct ``query()`` method for use outside of LangGraph
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from sqlmind.config import SQLAgentConfig
from sqlmind.core.connection import DatabaseConnection
from sqlmind.core.introspect import SchemaIntrospector
from sqlmind.core.schema_index import SchemaIndex
from sqlmind.guardrails.base import GuardrailChain
from sqlmind.guardrails.builtin import ReadOnlyGuardrail

logger = logging.getLogger(__name__)


class SQLAgent:
    """The sqlmind SQL agent.

    Wires all pipeline components together and exposes them as LangGraph nodes.

    Parameters
    ----------
    connection:
        A sqlmind ``DatabaseConnection`` (``PostgresConnection`` or ``MySQLConnection``).
    llm:
        Any LLM that sqlmind supports. Can be:
        - A LangChain ``BaseChatModel`` (auto-wrapped)
        - A sqlmind ``LangChainAdapter``, ``OpenAIAdapter``, or ``AnthropicAdapter``
        - Any object implementing the ``LLMProvider`` protocol
    guardrails:
        List of ``Guardrail`` instances. ``ReadOnlyGuardrail`` is always prepended.
    config:
        ``SQLAgentConfig`` instance. Defaults to sensible production values.
    glossary:
        Optional ``Glossary`` for business term definitions.
    metrics:
        Optional ``MetricRegistry`` for canonical metric formulas.
    allowed_tables:
        Optional list of table names for RBAC scoping. Queries touching other tables
        will fail validation.
    dialect:
        SQL dialect for sqlglot parsing. Default: ``"postgres"``.

    Examples
    --------
    ::

        from sqlmind import SQLAgent
        from sqlmind.core import PostgresConnection
        from sqlmind.guardrails import ReadOnlyGuardrail, RowLimitGuardrail
        from langchain_openai import ChatOpenAI

        conn = PostgresConnection(url="postgresql://...")
        agent = SQLAgent(
            connection=conn,
            llm=ChatOpenAI(model="gpt-4o"),
            guardrails=[ReadOnlyGuardrail(), RowLimitGuardrail(500)],
        )

        # Use as a LangGraph node
        node = agent.as_node()

        # Use directly
        result = agent.query("How many users signed up last month?")
    """

    def __init__(
        self,
        connection: DatabaseConnection,
        llm: Any,
        guardrails: Optional[list[Any]] = None,
        config: Optional[SQLAgentConfig] = None,
        glossary: Optional[Any] = None,
        metrics: Optional[Any] = None,
        allowed_tables: Optional[list[str]] = None,
        dialect: str = "postgres",
        use_schema_index: bool = False,
    ) -> None:
        from sqlmind.llm.providers import make_provider
        from sqlmind.agent.generate import SQLGenerator
        from sqlmind.agent.validate import SQLValidator
        from sqlmind.agent.execute import SQLExecutor
        from sqlmind.agent.clarify import ClarificationEngine
        from sqlmind.agent.memory import ConversationMemory

        self._config = config or SQLAgentConfig()
        self._connection = connection
        self._llm = make_provider(llm)

        # Schema
        self._introspector = SchemaIntrospector(
            connection,
            ttl_seconds=self._config.schema_cache_ttl_seconds,
        )
        schema = self._introspector.get_schema()

        # Optionally build schema index for large schemas
        self._schema_index: Optional[SchemaIndex] = None
        if use_schema_index:
            self._schema_index = SchemaIndex(schema)
            self._schema_index.build()
        else:
            self._schema_index = None

        # Guardrails — ReadOnly always prepended
        guard_list = list(guardrails or [])
        if not any(isinstance(g, ReadOnlyGuardrail) for g in guard_list):
            guard_list.insert(0, ReadOnlyGuardrail())
        self._guardrail_chain = GuardrailChain(guard_list)

        # Memory
        self._memory = ConversationMemory.from_config(self._config)

        # Pipeline components
        self._generator = SQLGenerator(
            llm=self._llm,
            config=self._config,
            schema=schema,
            glossary=glossary,
            metrics=metrics,
            memory=self._memory,
        )
        self._validator = SQLValidator(
            dialect=dialect,
            allowed_tables=allowed_tables,
        )
        self._executor = SQLExecutor(
            connection=connection,
            generator=self._generator,
            config=self._config,
        )
        self._clarifier = ClarificationEngine(
            llm=self._llm,
            config=self._config,
        )

        logger.info(
            "SQLAgent initialised: %d guardrails, schema=%d tables, dialect=%s",
            len(self._guardrail_chain),
            len(schema.tables),
            dialect,
        )

    # ------------------------------------------------------------------
    # Shape A: Single drop-in LangGraph node
    # ------------------------------------------------------------------

    def as_node(self) -> Callable[[dict], dict]:
        """Return a single LangGraph node function that runs the full pipeline.

        The node reads ``state[config.input_state_key]`` (default: ``"user_query"``)
        and writes ``state[config.output_state_key]`` (default: ``"sql_result"``).

        ::

            graph.add_node("db", agent.as_node())
        """
        from sqlmind.integrations.langgraph_node import _make_pipeline_node
        return _make_pipeline_node(self)

    # ------------------------------------------------------------------
    # Direct query API (use outside of LangGraph)
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict[str, Any]:
        """Run the full pipeline synchronously and return a result dict.

        Parameters
        ----------
        question:
            Natural-language question about your database.

        Returns
        -------
        dict with keys:
            - ``success``: bool
            - ``sql``: str — the executed SQL
            - ``rows``: list of dicts — query result
            - ``columns``: list of str
            - ``row_count``: int
            - ``explanation``: str
            - ``clarification_question``: str | None — set if question was ambiguous
            - ``error``: str | None
            - ``execution_time_ms``: float
            - ``attempts``: int
        """
        from sqlmind.guardrails.base import GuardrailViolation

        # Clarify
        clarify_result = self._clarifier.should_clarify(question)
        if clarify_result.needs_clarification:
            return {
                "success": False,
                "clarification_question": clarify_result.question,
                "sql": None,
                "rows": [],
                "columns": [],
                "row_count": 0,
                "explanation": None,
                "error": "Clarification needed.",
                "execution_time_ms": 0.0,
                "attempts": 0,
            }

        # Generate
        try:
            gen = self._generator.generate(question)
        except Exception as exc:  # noqa: BLE001
            return self._error_result(str(exc))

        # Post-generation clarification check
        post_clarify = self._clarifier.should_clarify(question, gen)
        if post_clarify.needs_clarification:
            return {
                "success": False,
                "clarification_question": post_clarify.question,
                "sql": gen.sql,
                "rows": [],
                "columns": [],
                "row_count": 0,
                "explanation": gen.explanation,
                "error": "Clarification needed.",
                "execution_time_ms": 0.0,
                "attempts": 0,
            }

        # Guardrails
        try:
            self._guardrail_chain.run(gen, context={"config": self._config})
        except GuardrailViolation as exc:
            return self._error_result(str(exc), sql=gen.sql, explanation=gen.explanation)

        # Validate
        val = self._validator.validate(gen)
        if not val.valid:
            return self._error_result(val.error_summary, sql=gen.sql, explanation=gen.explanation)

        # Execute
        exec_result = self._executor.execute(gen, question)

        # Memory
        self._memory.add_from_result(
            question=question,
            sql=exec_result.sql_executed or gen.sql,
            rows=exec_result.rows,
            confidence=gen.confidence,
            error=exec_result.error,
        )

        return {
            "success": exec_result.success,
            "sql": exec_result.sql_executed or gen.sql,
            "rows": exec_result.rows,
            "columns": exec_result.columns,
            "row_count": exec_result.row_count,
            "explanation": gen.explanation,
            "clarification_question": None,
            "error": exec_result.error,
            "execution_time_ms": exec_result.execution_time_ms,
            "attempts": exec_result.attempts,
        }

    def refresh_schema(self) -> None:
        """Force a schema refresh from the database."""
        schema = self._introspector.refresh()
        self._generator._schema = schema
        if self._schema_index is not None:
            self._schema_index = SchemaIndex(schema)
            self._schema_index.build()
        logger.info("Schema refreshed: %d tables.", len(schema.tables))

    def clear_memory(self) -> None:
        """Clear conversation history."""
        self._memory.clear()

    @staticmethod
    def _error_result(
        error: str,
        sql: Optional[str] = None,
        explanation: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "success": False,
            "sql": sql,
            "rows": [],
            "columns": [],
            "row_count": 0,
            "explanation": explanation,
            "clarification_question": None,
            "error": error,
            "execution_time_ms": 0.0,
            "attempts": 0,
        }

    def __repr__(self) -> str:
        return (
            f"SQLAgent("
            f"guardrails={len(self._guardrail_chain)}, "
            f"memory={len(self._memory)} turns)"
        )
