# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses [Semantic Versioning](https://semver.org/).

---

## [0.1.1] — 2026-07-02

### Fixed
- Corrected GitHub repository URL in package metadata (`aviiiii01/sqlmind`)

---

## [0.1.0] — 2026-07-01

### Added
- `SQLAgent` orchestrator — full NL→SQL pipeline in a single class
- `SQLAgentConfig` — central dataclass for all tuneable parameters
- **Core layer**
  - `PostgresConnection` and `MySQLConnection` — read-only by default (session-level enforcement)
  - `SchemaIntrospector` — auto-introspects tables, columns, types, FKs; TTL-cached
  - `SchemaIndex` — optional embedding-based schema retrieval for 100+ table schemas
- **Semantic layer**
  - `Glossary` — YAML/JSON/dict backends; pluggable `GlossaryBackend` protocol for custom storage
  - `MetricRegistry` — canonical metric formula injection (MRR, churn, ARR, etc.)
- **Agent pipeline**
  - `ClarificationEngine` — LLM-based ambiguity detection; generates clarifying questions
  - `SQLGenerator` — NL→SQL with structured output (SQL + explanation + confidence score)
  - `SQLValidator` — sqlglot-based static validation + RBAC table scoping
  - `SQLExecutor` — execution with self-correction retry loop (capped at N attempts, thread timeout)
  - `ConversationMemory` — sliding-window multi-turn context
- **Guardrails**
  - `Guardrail` abstract base + `GuardrailChain` (fail-closed, explainable violations)
  - `ReadOnlyGuardrail` — AST-level detection of INSERT/UPDATE/DELETE/DROP
  - `RowLimitGuardrail` — injects/enforces LIMIT clause
  - `TimeoutGuardrail` — wall-clock execution timeout
  - `BlockedColumnsGuardrail` — PII/sensitive column protection
  - `BlockedTablesGuardrail` — restricted table access control
  - `GuardrailRegistry` — global/DI-friendly custom guardrail management
- **LLM providers** — protocol-first, fully provider-agnostic
  - `LangChainAdapter` — wraps any LangChain `BaseChatModel` (100+ providers)
  - `OpenAIAdapter` — direct OpenAI (supports OpenAI-compatible APIs: Groq, Together, Ollama)
  - `AnthropicAdapter` — direct Anthropic
  - `make_provider()` — auto-detects and wraps any LLM
- **LangGraph integration** (two shapes)
  - `SQLAgent.as_node()` — single drop-in node (full pipeline)
  - `clarify_node`, `generate_node`, `validate_node`, `execute_node` — exploded nodes for custom routing
  - `SQLAgentState` TypedDict — shared state contract
- 43 unit tests covering guardrails, validation, semantic layer, LLM adapters
- `examples/simple_graph.py` — Shape A demo
- `examples/advanced_graph.py` — Shape B with human-in-loop routing
- `examples/glossary.yaml` — sample semantic layer config

---

[0.1.1]: https://github.com/aviiiii01/sqlmind/releases/tag/v0.1.1
[0.1.0]: https://github.com/aviiiii01/sqlmind/releases/tag/v0.1.0
