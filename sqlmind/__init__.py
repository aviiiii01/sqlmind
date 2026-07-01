"""
sqlmind
---------
LangGraph-native NL→SQL agent library with pluggable guardrails and semantic layer.

Quick start
-----------
::

    from sqlmind import SQLAgent, SQLAgentConfig
    from sqlmind.core import PostgresConnection
    from sqlmind.guardrails import ReadOnlyGuardrail, RowLimitGuardrail, BlockedColumnsGuardrail
    from sqlmind.semantic import Glossary, MetricRegistry

    # 1. Connect (read-only by default)
    conn = PostgresConnection(url="postgresql://user:pass@host/mydb")

    # 2. Semantic layer (optional but recommended)
    glossary = Glossary.from_yaml("glossary.yaml")
    metrics = MetricRegistry()
    metrics.define("MRR", "Monthly Recurring Revenue", formula="SUM(amount) WHERE cycle='monthly'")

    # 3. Guardrails
    guardrails = [
        ReadOnlyGuardrail(),
        RowLimitGuardrail(max_rows=500),
        BlockedColumnsGuardrail(columns=["ssn", "password_hash"]),
    ]

    # 4. Build agent (any LLM — LangChain, OpenAI, Anthropic, custom)
    from langchain_openai import ChatOpenAI
    agent = SQLAgent(
        connection=conn,
        llm=ChatOpenAI(model="gpt-4o"),
        guardrails=guardrails,
        glossary=glossary,
        metrics=metrics,
    )

    # 5a. Use as a single LangGraph node (drop-in)
    from langgraph.graph import StateGraph, END
    graph = StateGraph(dict)
    graph.add_node("db", agent.as_node())
    graph.set_entry_point("db")
    graph.add_edge("db", END)
    app = graph.compile()
    result = app.invoke({"user_query": "How many users signed up last month?"})

    # 5b. Use as exploded LangGraph nodes (power users)
    from sqlmind.integrations import clarify_node, generate_node, validate_node, execute_node

    # 5c. Use directly (outside LangGraph)
    result = agent.query("Show me top 10 customers by revenue")
"""

from sqlmind._agent import SQLAgent
from sqlmind.config import SQLAgentConfig

from sqlmind.core import (
    DatabaseConnection,
    PostgresConnection,
    MySQLConnection,
    SchemaIntrospector,
    SchemaInfo,
    TableInfo,
    ColumnInfo,
)

from sqlmind.guardrails import (
    Guardrail,
    GuardrailResult,
    GuardrailChain,
    GuardrailViolation,
    ReadOnlyGuardrail,
    RowLimitGuardrail,
    TimeoutGuardrail,
    BlockedColumnsGuardrail,
    BlockedTablesGuardrail,
    GuardrailRegistry,
    register_guardrail,
)

from sqlmind.semantic import (
    Glossary,
    GlossaryEntry,
    MetricRegistry,
    MetricDefinition,
)

from sqlmind.llm import (
    LLMProvider,
    LLMMessage,
    LLMResponse,
    LangChainAdapter,
    OpenAIAdapter,
    AnthropicAdapter,
    make_provider,
)

from sqlmind.agent import (
    GeneratedQuery,
    SQLGenerator,
    SQLValidator,
    ValidationResult,
    SQLExecutor,
    ExecutionResult,
    ClarificationEngine,
    ClarifyResult,
    ConversationMemory,
    ConversationTurn,
)

__version__ = "0.1.1"
__author__ = "sqlmind contributors"

__all__ = [
    # Main agent
    "SQLAgent",
    "SQLAgentConfig",
    # Core
    "DatabaseConnection",
    "PostgresConnection",
    "MySQLConnection",
    "SchemaIntrospector",
    "SchemaInfo",
    "TableInfo",
    "ColumnInfo",
    # Guardrails
    "Guardrail",
    "GuardrailResult",
    "GuardrailChain",
    "GuardrailViolation",
    "ReadOnlyGuardrail",
    "RowLimitGuardrail",
    "TimeoutGuardrail",
    "BlockedColumnsGuardrail",
    "BlockedTablesGuardrail",
    "GuardrailRegistry",
    "register_guardrail",
    # Semantic
    "Glossary",
    "GlossaryEntry",
    "MetricRegistry",
    "MetricDefinition",
    # LLM
    "LLMProvider",
    "LLMMessage",
    "LLMResponse",
    "LangChainAdapter",
    "OpenAIAdapter",
    "AnthropicAdapter",
    "make_provider",
    # Agent components
    "GeneratedQuery",
    "SQLGenerator",
    "SQLValidator",
    "ValidationResult",
    "SQLExecutor",
    "ExecutionResult",
    "ClarificationEngine",
    "ClarifyResult",
    "ConversationMemory",
    "ConversationTurn",
]
