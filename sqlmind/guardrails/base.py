"""
sqlmind.guardrails.base
--------------------------
Abstract Guardrail interface and chain runner.

The guardrail system is sqlmind's key trust-and-safety layer. Every generated
query passes through a chain of guardrails before it is executed.

Design principles
-----------------
- **Fail closed**: any guardrail violation blocks execution.
- **Explainable**: violations include a human-readable reason returned to the user.
- **Composable**: guardrails are independent, stackable, and testable in isolation.
- **Pluggable**: implement ``Guardrail`` and pass it to ``SQLAgent(guardrails=[...])``.

Custom guardrail example
------------------------
::

    from sqlmind.guardrails import Guardrail, GuardrailResult

    class NoDeleteOnWeekendsGuardrail(Guardrail):
        def check(self, query, context):
            import datetime
            is_weekend = datetime.date.today().weekday() >= 5
            has_delete = "DELETE" in query.sql.upper()
            if is_weekend and has_delete:
                return GuardrailResult(
                    passed=False,
                    reason="DELETE queries are blocked on weekends per data policy.",
                    guardrail_name=self.name,
                )
            return GuardrailResult(passed=True, guardrail_name=self.name)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sqlmind.agent.generate import GeneratedQuery

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class GuardrailResult:
    """Result from a single guardrail check."""
    passed: bool
    guardrail_name: str = ""
    reason: str | None = None           # Human-readable block reason
    metadata: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed


@dataclass
class GuardrailViolation(Exception):
    """Raised by GuardrailChain when any guardrail blocks a query."""
    result: GuardrailResult

    def __str__(self) -> str:
        return (
            f"Query blocked by {self.result.guardrail_name!r}: "
            f"{self.result.reason or 'no reason provided'}"
        )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Guardrail(ABC):
    """Base class for all sqlmind guardrails.

    Subclass this and implement :meth:`check`. That's all that's required.

    The ``name`` property defaults to the class name but can be overridden.
    """

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        """Evaluate the query against this guardrail.

        Parameters
        ----------
        query:
            The ``GeneratedQuery`` produced by the generation step.
        context:
            Arbitrary context dict — contains keys such as ``user_id``,
            ``allowed_tables``, ``connection``, ``config``.

        Returns
        -------
        GuardrailResult
            ``passed=True`` to allow, ``passed=False`` to block (with reason).
        """

    def __repr__(self) -> str:
        return f"{self.name}()"


# ---------------------------------------------------------------------------
# Chain runner
# ---------------------------------------------------------------------------

class GuardrailChain:
    """Runs a list of guardrails in order; fails closed on the first violation.

    Parameters
    ----------
    guardrails:
        Ordered list of ``Guardrail`` instances.
    raise_on_violation:
        If True (default), raises ``GuardrailViolation`` on block.
        If False, returns the failing ``GuardrailResult`` instead.
    """

    def __init__(
        self,
        guardrails: list[Guardrail],
        raise_on_violation: bool = True,
    ) -> None:
        self._guardrails = guardrails
        self._raise = raise_on_violation

    def run(
        self, query: "GeneratedQuery", context: dict[str, Any]
    ) -> GuardrailResult:
        """Run all guardrails and return the first blocking result (or pass).

        Raises
        ------
        GuardrailViolation
            If any guardrail blocks and ``raise_on_violation=True``.
        """
        for guardrail in self._guardrails:
            try:
                result = guardrail.check(query, context)
            except GuardrailViolation:
                raise
            except Exception as exc:  # noqa: BLE001
                # Guard against guardrail bugs blocking the chain — log and continue
                logger.error(
                    "Guardrail %r raised an unexpected exception: %s. Failing closed.",
                    guardrail.name,
                    exc,
                )
                result = GuardrailResult(
                    passed=False,
                    guardrail_name=guardrail.name,
                    reason=f"Internal guardrail error: {exc}",
                )

            if not result.passed:
                logger.warning(
                    "Query blocked by guardrail %r: %s", guardrail.name, result.reason
                )
                if self._raise:
                    raise GuardrailViolation(result=result)
                return result

            logger.debug("Guardrail %r passed.", guardrail.name)

        return GuardrailResult(passed=True, guardrail_name="all")

    def append(self, guardrail: Guardrail) -> None:
        self._guardrails.append(guardrail)

    def __len__(self) -> int:
        return len(self._guardrails)

    def __repr__(self) -> str:
        names = [g.name for g in self._guardrails]
        return f"GuardrailChain({names})"
