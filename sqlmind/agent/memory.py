"""
sqlmind.agent.memory
-----------------------
Multi-turn conversation memory for sqlmind.

Stores (question, sql, result_summary) tuples and injects them into the
LLM context so follow-up queries work naturally:

    User: "Show me revenue by month for 2024"
    Agent: [generates SQL, executes, returns result]
    User: "Now filter to only the US region"
    Agent: [knows previous query from memory → correct SQL generated]

The memory window is capped at ``SQLAgentConfig.memory_window`` turns to
keep the context size manageable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from sqlmind.config import SQLAgentConfig

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in the conversation history."""
    question: str
    sql: str
    result_summary: str        # e.g. "Returned 12 rows. Top result: revenue=$1.2M"
    confidence: float = 1.0
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prompt_text(self) -> str:
        parts = [
            f"[Turn {self.metadata.get('turn_number', '?')}]",
            f"User: {self.question}",
            f"SQL: {self.sql}",
            f"Result: {self.result_summary}",
        ]
        if self.error:
            parts.append(f"Error: {self.error}")
        return "\n".join(parts)


class ConversationMemory:
    """Sliding-window conversation memory.

    Parameters
    ----------
    window:
        Number of turns to retain in context. Older turns are dropped.
    """

    def __init__(self, window: int = 10) -> None:
        self._window = window
        self._turns: list[ConversationTurn] = []
        self._turn_count = 0

    def add(self, turn: ConversationTurn) -> None:
        """Append a completed turn to memory."""
        self._turn_count += 1
        turn.metadata["turn_number"] = self._turn_count
        self._turns.append(turn)

        # Trim to window size
        if len(self._turns) > self._window:
            self._turns = self._turns[-self._window:]
            logger.debug("Memory trimmed to %d turns (window=%d)", len(self._turns), self._window)

    def add_from_result(
        self,
        question: str,
        sql: str,
        rows: list[dict[str, Any]],
        confidence: float = 1.0,
        error: Optional[str] = None,
    ) -> None:
        """Convenience: add a turn from raw execution data."""
        summary = self._summarize_result(rows, error)
        self.add(ConversationTurn(
            question=question,
            sql=sql,
            result_summary=summary,
            confidence=confidence,
            error=error,
        ))

    def is_empty(self) -> bool:
        return len(self._turns) == 0

    def get_turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    def clear(self) -> None:
        self._turns.clear()
        self._turn_count = 0

    def to_prompt_text(self) -> str:
        """Format the conversation history for LLM context injection."""
        if not self._turns:
            return ""
        lines = ["## Conversation History (most recent last)", ""]
        for turn in self._turns:
            lines.append(turn.to_prompt_text())
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _summarize_result(rows: list[dict[str, Any]], error: Optional[str]) -> str:
        if error:
            return f"Error: {error}"
        if not rows:
            return "Returned 0 rows."
        summary = f"Returned {len(rows)} row(s)."
        if rows:
            first = rows[0]
            snippet = ", ".join(f"{k}={v}" for k, v in list(first.items())[:3])
            summary += f" First row: {snippet}."
        return summary

    @classmethod
    def from_config(cls, config: "SQLAgentConfig") -> "ConversationMemory":
        return cls(window=config.memory_window)

    def __len__(self) -> int:
        return len(self._turns)

    def __repr__(self) -> str:
        return f"ConversationMemory(turns={len(self._turns)}, window={self._window})"
