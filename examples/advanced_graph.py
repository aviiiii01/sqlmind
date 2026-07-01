"""
examples/advanced_graph.py
----------------------------
Shape B: Exploded sub-graph — full control flow.

Each pipeline step is its own LangGraph node. This lets you:
- Route to a human-in-the-loop node on low confidence
- Add custom validation between steps
- Retry only specific steps
- Add logging/tracing nodes between pipeline steps

Run:
    pip install sqlmind[langgraph,openai,postgres]
    OPENAI_API_KEY=sk-... python examples/advanced_graph.py
"""

import os
from typing import TypedDict, Optional, Any

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from sqlmind import SQLAgent, SQLAgentConfig
from sqlmind.core import PostgresConnection
from sqlmind.guardrails import ReadOnlyGuardrail, RowLimitGuardrail
from sqlmind.integrations import (
    SQLAgentState,
    clarify_node,
    generate_node,
    validate_node,
    execute_node,
)


# ---------------------------------------------------------------------------
# Extend the shared state with your own fields
# ---------------------------------------------------------------------------

class MyAppState(SQLAgentState):
    user_id: str
    human_approved: bool


# ---------------------------------------------------------------------------
# Configure agent
# ---------------------------------------------------------------------------

conn = PostgresConnection(
    url=os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/mydb")
)

agent = SQLAgent(
    connection=conn,
    llm=ChatOpenAI(model="gpt-4o", temperature=0),
    guardrails=[ReadOnlyGuardrail(), RowLimitGuardrail(500)],
    config=SQLAgentConfig(confidence_threshold=0.65, max_retries=3),
)


# ---------------------------------------------------------------------------
# Custom nodes (your own logic between pipeline steps)
# ---------------------------------------------------------------------------

def human_in_loop_node(state: MyAppState) -> MyAppState:
    """
    Simulates a human-in-the-loop approval step.
    In production: this would pause the graph and wait for a human response
    via a UI, Slack, or email. With LangGraph's interrupt() mechanism.
    """
    q = state.get("clarification_question", "Could you clarify your question?")
    print(f"\n[Human-in-loop] Agent needs input: {q}")
    # Simulate: in real life, pause here and wait for user input
    clarified = input("Your clarification: ").strip()
    return {
        **state,
        "user_query": clarified,          # Override with the clarified question
        "needs_clarification": False,
        "clarification_question": None,
        "human_approved": True,
    }


def low_confidence_warning_node(state: MyAppState) -> MyAppState:
    """Logs a warning when confidence is below threshold but proceeds anyway."""
    confidence = state.get("sql_confidence", 1.0)
    print(f"[Warning] Low confidence SQL generated: {confidence:.2f}. Proceeding anyway.")
    return state


def format_result_node(state: MyAppState) -> MyAppState:
    """Pretty-print the result after execution."""
    if state.get("success"):
        rows = state.get("sql_result", [])
        print(f"\n[Result] {state.get('row_count', 0)} rows from: {state.get('sql_executed', '')}")
        for r in rows[:5]:
            print(f"  {r}")
    else:
        print(f"\n[Error] {state.get('error')}")
    return state


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------

def route_after_clarify(state: MyAppState) -> str:
    """Route to human-in-loop if clarification is needed, else proceed to generate."""
    if state.get("needs_clarification"):
        return "human_in_loop"
    return "generate"


def route_after_validate(state: MyAppState) -> str:
    """Route to execute if valid; end with error if not."""
    if not state.get("validation_passed", True):
        return "validation_failed"
    confidence = state.get("sql_confidence", 1.0)
    if confidence < 0.4:
        return "low_confidence_warning"
    return "execute"


def route_after_execute(state: MyAppState) -> str:
    if state.get("success"):
        return "format_result"
    return "execution_failed"


# ---------------------------------------------------------------------------
# Build exploded graph
# ---------------------------------------------------------------------------

def build_advanced_graph():
    graph = StateGraph(MyAppState)

    # sqlmind pipeline nodes — each step is composable
    graph.add_node("clarify",  clarify_node(agent))
    graph.add_node("generate", generate_node(agent))
    graph.add_node("validate", validate_node(agent))
    graph.add_node("execute",  execute_node(agent))

    # Your own nodes
    graph.add_node("human_in_loop",         human_in_loop_node)
    graph.add_node("low_confidence_warning", low_confidence_warning_node)
    graph.add_node("format_result",          format_result_node)

    # Entry
    graph.set_entry_point("clarify")

    # Edges
    graph.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"human_in_loop": "human_in_loop", "generate": "generate"},
    )
    graph.add_edge("human_in_loop", "generate")  # After clarification, re-generate
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {
            "execute": "execute",
            "low_confidence_warning": "low_confidence_warning",
            "validation_failed": END,
        },
    )
    graph.add_edge("low_confidence_warning", "execute")
    graph.add_conditional_edges(
        "execute",
        route_after_execute,
        {"format_result": "format_result", "execution_failed": END},
    )
    graph.add_edge("format_result", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_advanced_graph()

    result = app.invoke({
        "user_query": "Show me revenue by region for Q4",
        "user_id": "power-user-1",
        "human_approved": False,
    })

    print(f"\nFinal state: success={result.get('success')}, rows={result.get('row_count', 0)}")
