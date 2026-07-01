"""
sqlmind.semantic.glossary
----------------------------
Business term glossary — the semantic layer that separates sqlmind from
a vanilla ChatGPT-SQL demo.

Storing domain knowledge ("amt_cents = revenue in USD cents, divide by 100
for display", "status=3 means churned") alongside the schema means the LLM
doesn't have to guess, and business users get consistent, correct answers.

Storage backends
----------------
- **DictBackend** — in-memory dict (default, fastest, for tests and tiny glossaries)
- **YAMLBackend** — YAML file on disk (recommended for production, version-controlled)
- **JSONBackend** — JSON file (alternative to YAML)
- **Custom** — implement ``GlossaryBackend`` protocol and pass to ``Glossary(backend=...)``

Option B (DB/UI-backed) can be added later by implementing a ``DatabaseBackend``
that satisfies the same ``GlossaryBackend`` protocol.

Usage
-----
::

    # From YAML (recommended)
    glossary = Glossary.from_yaml("glossary.yaml")

    # From dict (testing / programmatic)
    glossary = Glossary.from_dict({
        "amt_cents": "Revenue in USD cents. Always divide by 100 before display.",
        "status": "User account status. 1=active, 2=trial, 3=churned, 4=suspended.",
    })

    # From JSON
    glossary = Glossary.from_json("glossary.json")

    # Inject into LLM context
    print(glossary.to_prompt_text())

YAML format example (glossary.yaml)
-------------------------------------
::

    # Business Glossary
    amt_cents:
      description: "Revenue in USD cents. Divide by 100 for display."
      example: "SELECT SUM(amt_cents) / 100 AS revenue_usd"
      tags: [revenue, finance]

    status:
      description: "User account status. 1=active, 2=trial, 3=churned, 4=suspended."
      tags: [user, lifecycle]

    # Shorthand: just a string
    mrr: "Monthly Recurring Revenue. See metric definitions for SQL formula."
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class GlossaryEntry:
    term: str
    description: str
    example: str | None = None
    tags: list[str] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        parts = [f"- **{self.term}**: {self.description}"]
        if self.example:
            parts.append(f"  Example: `{self.example}`")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Backend protocol — the extension point for Option B (DB/UI-backed)
# ---------------------------------------------------------------------------

@runtime_checkable
class GlossaryBackend(Protocol):
    """Protocol for pluggable glossary storage backends.

    To implement a custom backend (e.g. PostgreSQL-backed, Redis-cached):
    implement ``get_all`` and optionally ``get`` and ``upsert``.
    """

    def get_all(self) -> list[GlossaryEntry]: ...
    def get(self, term: str) -> GlossaryEntry | None: ...
    def upsert(self, entry: GlossaryEntry) -> None: ...


# ---------------------------------------------------------------------------
# Built-in backends
# ---------------------------------------------------------------------------

class DictBackend:
    """In-memory dict backend. Default for tests and tiny glossaries."""

    def __init__(self, entries: dict[str, GlossaryEntry] | None = None) -> None:
        self._store: dict[str, GlossaryEntry] = entries or {}

    def get_all(self) -> list[GlossaryEntry]:
        return list(self._store.values())

    def get(self, term: str) -> GlossaryEntry | None:
        return self._store.get(term.lower())

    def upsert(self, entry: GlossaryEntry) -> None:
        self._store[entry.term.lower()] = entry


class YAMLBackend:
    """YAML file backend — reloads on every call if ``hot_reload=True``."""

    def __init__(self, path: str | Path, hot_reload: bool = False) -> None:
        self._path = Path(path)
        self._hot_reload = hot_reload
        self._cache: list[GlossaryEntry] | None = None

    def _load(self) -> list[GlossaryEntry]:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("pyyaml is required: pip install pyyaml") from exc

        with self._path.open() as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        entries = []
        for term, value in data.items():
            if isinstance(value, str):
                entries.append(GlossaryEntry(term=term, description=value))
            elif isinstance(value, dict):
                entries.append(
                    GlossaryEntry(
                        term=term,
                        description=value.get("description", ""),
                        example=value.get("example"),
                        tags=value.get("tags", []),
                    )
                )
        return entries

    def get_all(self) -> list[GlossaryEntry]:
        if self._cache is None or self._hot_reload:
            self._cache = self._load()
        return self._cache

    def get(self, term: str) -> GlossaryEntry | None:
        return next((e for e in self.get_all() if e.term.lower() == term.lower()), None)

    def upsert(self, entry: GlossaryEntry) -> None:
        raise NotImplementedError("YAMLBackend does not support writes. Edit the YAML file directly.")


class JSONBackend:
    """JSON file backend."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def get_all(self) -> list[GlossaryEntry]:
        with self._path.open() as f:
            data: dict[str, Any] = json.load(f)
        entries = []
        for term, value in data.items():
            if isinstance(value, str):
                entries.append(GlossaryEntry(term=term, description=value))
            elif isinstance(value, dict):
                entries.append(GlossaryEntry(
                    term=term,
                    description=value.get("description", ""),
                    example=value.get("example"),
                    tags=value.get("tags", []),
                ))
        return entries

    def get(self, term: str) -> GlossaryEntry | None:
        return next((e for e in self.get_all() if e.term.lower() == term.lower()), None)

    def upsert(self, entry: GlossaryEntry) -> None:
        raise NotImplementedError("JSONBackend does not support writes.")


# ---------------------------------------------------------------------------
# Glossary — the public-facing API
# ---------------------------------------------------------------------------

class Glossary:
    """Business term glossary injected into every LLM generation call.

    Parameters
    ----------
    backend:
        A ``GlossaryBackend`` instance. Defaults to an empty ``DictBackend``.
    """

    def __init__(self, backend: GlossaryBackend | None = None) -> None:
        self._backend: GlossaryBackend = backend or DictBackend()

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path, hot_reload: bool = False) -> "Glossary":
        """Load glossary from a YAML file (recommended for production)."""
        return cls(backend=YAMLBackend(path, hot_reload=hot_reload))

    @classmethod
    def from_json(cls, path: str | Path) -> "Glossary":
        """Load glossary from a JSON file."""
        return cls(backend=JSONBackend(path))

    @classmethod
    def from_dict(cls, data: dict[str, str | dict[str, Any]]) -> "Glossary":
        """Load glossary from a Python dict (useful for tests and inline configs)."""
        entries: dict[str, GlossaryEntry] = {}
        for term, value in data.items():
            if isinstance(value, str):
                entries[term.lower()] = GlossaryEntry(term=term, description=value)
            elif isinstance(value, dict):
                entries[term.lower()] = GlossaryEntry(
                    term=term,
                    description=value.get("description", ""),
                    example=value.get("example"),
                    tags=value.get("tags", []),
                )
        return cls(backend=DictBackend(entries))

    @classmethod
    def from_backend(cls, backend: GlossaryBackend) -> "Glossary":
        """Use a custom backend (e.g. DB-backed for Option B)."""
        return cls(backend=backend)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    def get_all(self) -> list[GlossaryEntry]:
        return self._backend.get_all()

    def get(self, term: str) -> GlossaryEntry | None:
        return self._backend.get(term)

    def add(self, term: str, description: str, example: str | None = None, tags: list[str] | None = None) -> None:
        """Add or update a term programmatically."""
        self._backend.upsert(GlossaryEntry(term=term, description=description, example=example, tags=tags or []))

    def to_prompt_text(self) -> str:
        """Format the full glossary for injection into the LLM system prompt."""
        entries = self.get_all()
        if not entries:
            return ""
        lines = ["## Business Glossary", ""]
        for entry in entries:
            lines.append(entry.to_prompt_text())
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.get_all())

    def __repr__(self) -> str:
        return f"Glossary({len(self)} terms, backend={type(self._backend).__name__})"
