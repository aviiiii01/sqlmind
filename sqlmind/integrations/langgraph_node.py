"""
sqlmind.integrations.langgraph_node
--------------------------------------
First-class LangGraph integration for sqlmind.

Two shapes are supported:

Shape A — Single drop-in node
-------------------------------
One node does the entire pipeline (clarify → generate → guardrails → validate → execute → memory).
Returns the result into shared LangGraph state. Ideal for simple use cases.

::

    from sqlmind import SQLAgent
    from sqlmind.guardrails import ReadOnlyGuardrail, RowLimitGuardrail
    from langchain_openai import ChatOpenAI
    from langgraph.graph import StateGraph, END

    agent = SQLAgent(
        connection=conn,
        llm=ChatOpenAI(model="gpt-4o"),
        guardrails=[ReadOnlyGuardrail(), RowLimitGuardrail(500)],
    )

    graph = StateGraph(dict)
    graph.add_node("sql_agent", agent.as_node())
    graph.set_entry_point("sql_agent")
    graph.add_edge("sql_agent", END)
    app = graph.compile()

    result = app.invoke({"user_query": "How many users signed up last week?"})


Shape B — Exploded sub-graph (power users)
-------------------------------------------
Individual nodes are exposed for maximum control flow flexibility.
Wire them together yourself and add custom routing (e.g., human-in-the-loop on low confidence).

::

    from sqlmind import SQLAgent
    from sqlmind.integrations import clarify_node, generate_node, validate_node, execute_node
    from langgraph.graph import StateGraph, END

    agent = SQLAgent(connection=conn, llm=llm)

    graph = StateGraph(SQLAgentState)
    graph.add_node("clarify",  clarify_node(agent))
    graph.add_node("generate", generate_node(agent))
    graph.add_node("validate", validate_node(agent))
    graph.add_node("execute",  execute_node(agent))

    def route_after_clarify(state: SQLAgentState) -> str:
        if state.get("clarification_question"):
            return "human_in_loop"   # your own node
        return "generate"

    graph.set_entry_point("clarify")
    graph.add_conditional_edges("clarify", route_after_clarify, {
        "human_in_loop": "human_in_loop",
        "generate": "generate",
    })
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", "execute")
    graph.add_edge("execute", END)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from sqlmind._agent import SQLAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared LangGraph State TypedDict
# ---------------------------------------------------------------------------

try:
    from typing import TypedDict

    class SQLAgentState(TypedDict, total=False):
        """Shared state passed between sqlmind LangGraph nodes.

        All fields are optional (``total=False``) so you can use a subset and
        merge with your own state TypedDict.

        Merge with your own state::

            class MyState(SQLAgentState):
                user_id: str
                session_id: str
        """
        # Input
        user_query: str                            # The NL question from the user

        # Clarification step
        needs_clarification: bool
        clarification_question: Optional[str]      # Shown to the user

        # Generation step
        generated_sql: Optional[str]
        sql_explanation: Optional[str]
        sql_confidence: Optional[float]
        tables_used: list[str]
        columns_used: list[str]

        # Guardrail step
        guardrail_passed: bool
        guardrail_block_reason: Optional[str]

        # Validation step
        validation_passed: bool
        validation_errors: list[str]

        # Execution step
        sql_result: list[dict[str, Any]]           # The actual result rows
        sql_columns: list[str]
        row_count: int
        execution_attempts: int
        execution_time_ms: float
        sql_executed: str                          # Final SQL (after any guardrail rewrites)

        # Error / output
        error: Optional[str]
        success: bool

except ImportError:
    SQLAgentState = dict  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Shape A — Pipeline node function factory
# ---------------------------------------------------------------------------

def _make_pipeline_node(agent: "SQLAgent") -> Callable[[dict], dict]:
    """Return a single LangGraph node function that runs the full pipeline."""

    def _node(state: dict[str, Any]) -> dict[str, Any]:
        config = agent._config
        question_key = config.input_state_key
        result_key = config.output_state_key

        question = state.get(question_key, "")
        if not question:
            return {
                **state,
                "error": f"No question found in state key {question_key!r}.",
                "success": False,
            }

        # -- Clarify --
        clarify_result = agent._clarifier.should_clarify(question)
        if clarify_result.needs_clarification:
            logger.info("Clarification needed: %r", clarify_result.question)
            return {
                **state,
                "needs_clarification": True,
                "clarification_question": clarify_result.question,
                "success": False,
                result_key: None,
            }

        # -- Generate --
        try:
            gen_query = agent._generator.generate(question)
        except Exception as exc:  # noqa: BLE001
            return {**state, "error": f"SQL generation failed: {exc}", "success": False}

        # -- Check confidence for clarification (post-generation) --
        post_clarify = agent._clarifier.should_clarify(question, gen_query)
        if post_clarify.needs_clarification:
            return {
                **state,
                "needs_clarification": True,
                "clarification_question": post_clarify.question,
                "success": False,
                result_key: None,
            }

        # -- Guardrails --
        try:
            agent._guardrail_chain.run(gen_query, context={"config": config})
        except Exception as exc:  # noqa: BLE001
            block_reason = str(exc)
            return {
                **state,
                "guardrail_passed": False,
                "guardrail_block_reason": block_reason,
                "generated_sql": gen_query.sql,
                "error": block_reason,
                "success": False,
            }

        # -- Validate --
        validation = agent._validator.validate(gen_query)
        if not validation.valid:
            return {
                **state,
                "validation_passed": False,
                "validation_errors": validation.errors,
                "generated_sql": gen_query.sql,
                "error": validation.error_summary,
                "success": False,
            }

        # -- Execute --
        exec_result = agent._executor.execute(gen_query, question)

        # -- Memory --
        agent._memory.add_from_result(
            question=question,
            sql=exec_result.sql_executed or gen_query.sql,
            rows=exec_result.rows,
            confidence=gen_query.confidence,
            error=exec_result.error,
        )

        update: dict[str, Any] = {
            "needs_clarification": False,
            "clarification_question": None,
            "generated_sql": gen_query.sql,
            "sql_explanation": gen_query.explanation,
            "sql_confidence": gen_query.confidence,
            "tables_used": gen_query.tables_used,
            "columns_used": gen_query.columns_used,
            "guardrail_passed": True,
            "validation_passed": True,
            "validation_errors": [],
            "sql_executed": exec_result.sql_executed,
            "sql_columns": exec_result.columns,
            "row_count": exec_result.row_count,
            "execution_attempts": exec_result.attempts,
            "execution_time_ms": exec_result.execution_time_ms,
            "success": exec_result.success,
            "error": exec_result.error,
            result_key: exec_result.rows,
        }
        return {**state, **update}

    return _node


# ---------------------------------------------------------------------------
# Shape B — Individual node function factories
# ---------------------------------------------------------------------------

def clarify_node(agent: "SQLAgent") -> Callable[[dict], dict]:
    """Return a LangGraph node function for the clarification step only.

    Reads ``state["user_query"]``.
    Writes ``state["needs_clarification"]``, ``state["clarification_question"]``.

    Route on ``state["needs_clarification"]`` to send to human-in-loop or proceed to generate.
    """
    def _node(state: dict[str, Any]) -> dict[str, Any]:
        question = state.get(agent._config.input_state_key, "")
        result = agent._clarifier.should_clarify(question)
        return {
            **state,
            "needs_clarification": result.needs_clarification,
            "clarification_question": result.question if result.needs_clarification else None,
        }
    _node.__name__ = "sqlmind_clarify_node"
    return _node


def generate_node(agent: "SQLAgent") -> Callable[[dict], dict]:
    """Return a LangGraph node function for the SQL generation step only.

    Reads ``state["user_query"]``.
    Writes ``state["generated_sql"]``, ``state["sql_confidence"]``, etc.
    """
    def _node(state: dict[str, Any]) -> dict[str, Any]:
        question = state.get(agent._config.input_state_key, "")
        try:
            gen = agent._generator.generate(question)
            return {
                **state,
                "generated_sql": gen.sql,
                "sql_explanation": gen.explanation,
                "sql_confidence": gen.confidence,
                "tables_used": gen.tables_used,
                "columns_used": gen.columns_used,
                "_gen_query_obj": gen,   # internal: passed to subsequent nodes
            }
        except Exception as exc:  # noqa: BLE001
            return {**state, "error": f"Generation failed: {exc}", "success": False}
    _node.__name__ = "sqlmind_generate_node"
    return _node


def validate_node(agent: "SQLAgent") -> Callable[[dict], dict]:
    """Return a LangGraph node function for the validation step only.

    Reads ``state["_gen_query_obj"]`` (set by generate_node) or builds from ``state["generated_sql"]``.
    Writes ``state["validation_passed"]``, ``state["validation_errors"]``.
    """
    def _node(state: dict[str, Any]) -> dict[str, Any]:
        gen = state.get("_gen_query_obj")
        if gen is None:
            # Reconstruct from state (if used standalone)
            from sqlmind.agent.generate import GeneratedQuery
            gen = GeneratedQuery(
                sql=state.get("generated_sql", ""),
                explanation=state.get("sql_explanation", ""),
                confidence=state.get("sql_confidence", 0.5),
            )

        # Run guardrails first
        try:
            agent._guardrail_chain.run(gen, context={"config": agent._config})
            guardrail_passed = True
            guardrail_reason = None
        except Exception as exc:  # noqa: BLE001
            return {
                **state,
                "guardrail_passed": False,
                "guardrail_block_reason": str(exc),
                "validation_passed": False,
                "error": str(exc),
                "success": False,
                "_gen_query_obj": gen,
            }

        # SQL validation
        val_result = agent._validator.validate(gen)
        return {
            **state,
            "guardrail_passed": guardrail_passed,
            "guardrail_block_reason": guardrail_reason,
            "validation_passed": val_result.valid,
            "validation_errors": val_result.errors,
            "generated_sql": gen.sql,   # guardrails may have rewritten it
            "_gen_query_obj": gen,
        }
    _node.__name__ = "sqlmind_validate_node"
    return _node


def execute_node(agent: "SQLAgent") -> Callable[[dict], dict]:
    """Return a LangGraph node function for the execution step only.

    Reads ``state["_gen_query_obj"]`` and ``state["user_query"]``.
    Writes ``state["sql_result"]``, ``state["row_count"]``, ``state["success"]``, etc.
    """
    config = agent._config

    def _node(state: dict[str, Any]) -> dict[str, Any]:
        gen = state.get("_gen_query_obj")
        if gen is None:
            from sqlmind.agent.generate import GeneratedQuery
            gen = GeneratedQuery(
                sql=state.get("generated_sql", ""),
                explanation="",
                confidence=state.get("sql_confidence", 0.5),
            )

        question = state.get(config.input_state_key, "")
        exec_result = agent._executor.execute(gen, question)

        # Update memory
        agent._memory.add_from_result(
            question=question,
            sql=exec_result.sql_executed or gen.sql,
            rows=exec_result.rows,
            confidence=gen.confidence,
            error=exec_result.error,
        )

        update: dict[str, Any] = {
            config.output_state_key: exec_result.rows,
            "sql_result": exec_result.rows,
            "sql_columns": exec_result.columns,
            "row_count": exec_result.row_count,
            "sql_executed": exec_result.sql_executed,
            "execution_attempts": exec_result.attempts,
            "execution_time_ms": exec_result.execution_time_ms,
            "success": exec_result.success,
            "error": exec_result.error,
        }
        # Clean up internal state
        update.pop("_gen_query_obj", None)
        return {**state, **update}
    _node.__name__ = "sqlmind_execute_node"
    return _node
