"""sqlmind.guardrails — Pluggable guardrail system."""

from .base import Guardrail, GuardrailResult, GuardrailChain, GuardrailViolation
from .builtin import (
    ReadOnlyGuardrail,
    RowLimitGuardrail,
    TimeoutGuardrail,
    BlockedColumnsGuardrail,
    BlockedTablesGuardrail,
)
from .custom import GuardrailRegistry, register_guardrail

__all__ = [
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
]
