"""
sqlmind.agent.clarify
------------------------
Ambiguity detection and clarifying question generation.

When the generated query has low confidence (below ``config.confidence_threshold``),
or when the question is structurally ambiguous (multiple plausible interpretations,
missing time range, unknown entity), the clarify step generates a targeted question
to ask the user — rather than guessing and returning a wrong answer.

This is one of the biggest trust differentiators in sqlmind. Most NL→SQL tools
either guess wrong silently or produce confusing errors. sqlmind surfaces the
ambiguity transparently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sqlmind.agent.generate import GeneratedQuery
    from sqlmind.config import SQLAgentConfig
    from sqlmind.llm.providers import LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class ClarifyResult:
    """Result from the clarification step.

    Attributes
    ----------
    needs_clarification:
        True if the agent believes it needs more information before generating SQL.
    question:
        The clarifying question to surface to the user (only set if ``needs_clarification=True``).
    reason:
        Internal reason code for why clarification was triggered.
    """
    needs_clarification: bool
    question: Optional[str] = None
    reason: Optional[str] = None   # "low_confidence" | "ambiguous_entity" | "missing_time_range"

    def __bool__(self) -> bool:
        return self.needs_clarification


_CLARIFY_SYSTEM_PROMPT = """\
You are a SQL assistant helping a user query a database. Analyze the user's question and determine if it is ambiguous or underspecified.

A question is ambiguous if:
- It references an entity that could map to multiple tables or columns (e.g. "sales" could be revenue or a count of orders)
- It references a time period vaguely (e.g. "recent", "last year" without knowing the current date context)
- It asks for a metric without specifying the denominator or filter
- It uses a business term that has multiple plausible interpretations

If the question is ambiguous, return a single SHORT, specific clarifying question (one sentence).
If the question is clear enough to query, say it is clear.

Return JSON:
{
  "needs_clarification": true | false,
  "question": "<clarifying question if needed, else null>",
  "reason": "<one of: low_confidence, ambiguous_entity, missing_time_range, missing_filter, unclear>"
}
"""


class ClarificationEngine:
    """Detects ambiguity and generates clarifying questions.

    Parameters
    ----------
    llm:
        Any sqlmind ``LLMProvider``.
    config:
        ``SQLAgentConfig``.
    """

    def __init__(self, llm: "LLMProvider", config: "SQLAgentConfig") -> None:
        self._llm = llm
        self._config = config

    def should_clarify(
        self,
        question: str,
        generated_query: Optional["GeneratedQuery"] = None,
    ) -> ClarifyResult:
        """Determine if the question needs clarification before proceeding.

        Parameters
        ----------
        question:
            The user's raw question.
        generated_query:
            If the generator already ran and returned low confidence, pass it here.
            A confidence below ``config.confidence_threshold`` auto-triggers clarification
            without a second LLM call.

        Returns
        -------
        ClarifyResult
        """
        # Fast path: already-computed low confidence
        if generated_query is not None and not generated_query.is_confident(self._config.confidence_threshold):
            logger.debug(
                "Low confidence (%.2f < %.2f) — triggering clarification.",
                generated_query.confidence,
                self._config.confidence_threshold,
            )
            question_text = self._generate_question_for_low_confidence(question)
            return ClarifyResult(
                needs_clarification=True,
                question=question_text,
                reason="low_confidence",
            )

        # LLM-based ambiguity detection
        return self._detect_ambiguity(question)

    def _detect_ambiguity(self, question: str) -> ClarifyResult:
        from sqlmind.llm.providers import LLMMessage

        messages = [
            LLMMessage(role="system", content=_CLARIFY_SYSTEM_PROMPT),
            LLMMessage(role="user", content=f"Question: {question}"),
        ]

        try:
            raw = self._llm.complete_structured(
                messages,
                schema=_ClarifySchema,
                temperature=0.0,
            )
            needs = bool(raw.get("needs_clarification", False))
            return ClarifyResult(
                needs_clarification=needs,
                question=raw.get("question") if needs else None,
                reason=raw.get("reason"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Clarification detection failed: %s. Proceeding without clarification.", exc)
            return ClarifyResult(needs_clarification=False)

    def _generate_question_for_low_confidence(self, question: str) -> str:
        from sqlmind.llm.providers import LLMMessage

        prompt = (
            "The user asked: {q!r}\n\n"
            "The SQL generator was not confident enough to produce a reliable query. "
            "Generate a single, short clarifying question that would help disambiguate "
            "the user's intent. Return ONLY the question, no explanation."
        ).format(q=question)

        try:
            response = self._llm.complete(
                [LLMMessage(role="user", content=prompt)],
                temperature=0.0,
            )
            return response.content.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not generate clarifying question: %s", exc)
            return (
                "Your question is a bit ambiguous. "
                "Could you provide more details about what you're looking for?"
            )


# Pydantic schema for structured output
try:
    from pydantic import BaseModel, Field
    from typing import Literal

    class _ClarifySchema(BaseModel):
        needs_clarification: bool
        question: Optional[str] = None
        reason: Optional[str] = None

except ImportError:
    _ClarifySchema = dict  # type: ignore[assignment,misc]
