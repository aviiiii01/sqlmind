"""
examples/simple_graph.py
--------------------------
Shape A: Drop-in single node.

The entire sqlmind pipeline (clarify → generate → guardrails → validate → execute)
runs inside ONE LangGraph node. The result lands in shared state.

Run:
    pip install sqlmind[langgraph,openai,postgres]
    OPENAI_API_KEY=sk-... python examples/simple_graph.py
"""

import os
from typing import TypedDict, Optional, Any

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from sqlmind import SQLAgent, SQLAgentConfig
from sqlmind.core import PostgresConnection
from sqlmind.guardrails import (
    ReadOnlyGuardrail,
    RowLimitGuardrail,
    BlockedColumnsGuardrail,
)
from sqlmind.semantic import Glossary, MetricRegistry


# ---------------------------------------------------------------------------
# Define your LangGraph state
# ---------------------------------------------------------------------------

class AppState(TypedDict, total=False):
    # Your app's own fields
    user_query: str
    user_id: str

    # sqlmind writes these
    sql_result: list[dict[str, Any]]
    sql_executed: str
    row_count: int
    success: bool
    error: Optional[str]
    clarification_question: Optional[str]


# ---------------------------------------------------------------------------
# Configure sqlmind
# ---------------------------------------------------------------------------

conn = PostgresConnection(
    url=os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/mydb")
)

glossary = Glossary.from_yaml("examples/glossary.yaml")

metrics = MetricRegistry()
metrics.define(
    name="mrr",
    description="Monthly Recurring Revenue",
    formula="SELECT SUM(subscription_amount) FROM subscriptions WHERE billing_cycle = 'monthly' AND status = 1",
    unit="USD",
    aliases=["monthly_recurring_revenue"],
)
metrics.define(
    name="churn_rate",
    description="Customer churn rate for the period",
    formula="COUNT(churned_customers) / COUNT(total_customers) * 100",
    unit="percent",
)

agent = SQLAgent(
    connection=conn,
    llm=ChatOpenAI(model="gpt-4o", temperature=0),
    guardrails=[
        ReadOnlyGuardrail(),
        RowLimitGuardrail(max_rows=500),
        BlockedColumnsGuardrail(columns=["password_hash", "ssn", "credit_card"]),
    ],
    config=SQLAgentConfig(
        confidence_threshold=0.65,
        max_retries=3,
        input_state_key="user_query",
        output_state_key="sql_result",
    ),
    glossary=glossary,
    metrics=metrics,
)


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AppState)

    # ↓ This is all you need — one line to add the whole DB pipeline as a node
    graph.add_node("db_query", agent.as_node())

    graph.set_entry_point("db_query")
    graph.add_edge("db_query", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_graph()

    questions = [
        "How many active users do we have?",
        "Show me the top 5 customers by revenue this month",
        "What is our current MRR?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print("=" * 60)

        result = app.invoke({"user_query": q, "user_id": "demo-user"})

        if result.get("clarification_question"):
            print(f"⚠ Needs clarification: {result['clarification_question']}")
        elif result.get("success"):
            print(f"✓ SQL: {result.get('sql_executed', '')}")
            print(f"✓ {result.get('row_count', 0)} rows returned")
            for row in result.get("sql_result", [])[:3]:
                print(f"  {row}")
        else:
            print(f"✗ Error: {result.get('error', 'Unknown error')}")
