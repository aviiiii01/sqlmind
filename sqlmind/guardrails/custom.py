"""
sqlmind.guardrails.custom
-----------------------------
User-defined guardrail registration utilities.

Developers can register their own guardrails globally (useful for DI frameworks)
or simply instantiate and pass them directly to SQLAgent::

    from sqlmind.guardrails import Guardrail, GuardrailResult

    class MyGuardrail(Guardrail):
        def check(self, query, context):
            ...

    # Option A: pass directly (recommended)
    agent = SQLAgent(connection=conn, llm=llm, guardrails=[MyGuardrail()])

    # Option B: register globally and reference by name
    from sqlmind.guardrails.custom import register_guardrail, GuardrailRegistry
    register_guardrail("my_guardrail", MyGuardrail())
    registry = GuardrailRegistry.global_registry()
    agent = SQLAgent(connection=conn, llm=llm, guardrails=registry.get_all())
"""

from __future__ import annotations

import logging
from typing import Any

from .base import Guardrail

logger = logging.getLogger(__name__)


class GuardrailRegistry:
    """A named registry of guardrail instances.

    Useful for applications that want to manage guardrails centrally
    (e.g. loaded from a config file) rather than instantiating them inline.
    """

    _global: "GuardrailRegistry | None" = None

    def __init__(self) -> None:
        self._registry: dict[str, Guardrail] = {}

    @classmethod
    def global_registry(cls) -> "GuardrailRegistry":
        """Return (or create) the process-level global registry."""
        if cls._global is None:
            cls._global = cls()
        return cls._global

    def register(self, name: str, guardrail: Guardrail) -> None:
        """Register a guardrail by name. Overwrites if name already exists."""
        if name in self._registry:
            logger.warning("Guardrail %r already registered — overwriting.", name)
        self._registry[name] = guardrail
        logger.debug("Registered guardrail: %r -> %s", name, type(guardrail).__name__)

    def get(self, name: str) -> Guardrail:
        """Retrieve a guardrail by name. Raises KeyError if not found."""
        if name not in self._registry:
            raise KeyError(
                f"Guardrail {name!r} not found in registry. "
                f"Available: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def get_all(self) -> list[Guardrail]:
        """Return all registered guardrails in registration order."""
        return list(self._registry.values())

    def unregister(self, name: str) -> None:
        """Remove a guardrail from the registry."""
        self._registry.pop(name, None)

    def clear(self) -> None:
        """Clear all registered guardrails."""
        self._registry.clear()

    def __len__(self) -> int:
        return len(self._registry)

    def __repr__(self) -> str:
        return f"GuardrailRegistry({list(self._registry.keys())})"


def register_guardrail(name: str, guardrail: Guardrail) -> None:
    """Convenience function to register a guardrail in the global registry."""
    GuardrailRegistry.global_registry().register(name, guardrail)
