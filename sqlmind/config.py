"""
sqlmind.config
----------------
Central configuration dataclass for SQLAgent. Pass an instance to SQLAgent(config=...) or
let it be constructed from keyword arguments automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SQLAgentConfig:
    """All tuneable parameters for the sqlmind SQL agent.

    Parameters
    ----------
    max_retries:
        How many self-correction attempts the execute loop makes before giving up. Default: 3.
    confidence_threshold:
        If generated query confidence is below this value, the clarify node is triggered.
        Range 0.0–1.0. Default: 0.6.
    max_rows:
        Hard cap on rows returned. Injected into/enforced on every generated query. Default: 1000.
    query_timeout_seconds:
        Maximum execution time (wall-clock) per query attempt. Default: 30.
    memory_window:
        Number of prior (query, result) turns kept in multi-turn context. Default: 10.
    input_state_key:
        Key in LangGraph state that holds the user's natural-language question. Default: "user_query".
    output_state_key:
        Key in LangGraph state where the agent writes its result. Default: "sql_result".
    verbose:
        Emit debug-level logs for each pipeline step. Default: False.
    schema_cache_ttl_seconds:
        How long the introspected schema is cached before re-fetching. 0 = never expire. Default: 300.
    llm_temperature:
        Temperature passed to the LLM for SQL generation. Lower = more deterministic. Default: 0.0.
    system_prompt_prefix:
        Optional extra instructions prepended to the system prompt. Useful for domain-specific context.
    """

    max_retries: int = 3
    confidence_threshold: float = 0.6
    max_rows: int = 1000
    query_timeout_seconds: int = 30
    memory_window: int = 10
    input_state_key: str = "user_query"
    output_state_key: str = "sql_result"
    verbose: bool = False
    schema_cache_ttl_seconds: int = 300
    llm_temperature: float = 0.0
    system_prompt_prefix: Optional[str] = None

    # Internal / advanced
    _extra: dict = field(default_factory=dict, repr=False)

    def with_overrides(self, **kwargs: object) -> "SQLAgentConfig":
        """Return a shallow copy with specified fields overridden."""
        import dataclasses
        current = dataclasses.asdict(self)
        current.pop("_extra", None)
        current.update(kwargs)
        return SQLAgentConfig(**current)
