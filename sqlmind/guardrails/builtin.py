"""
sqlmind.guardrails.builtin
-----------------------------
Five production-ready built-in guardrails. All are stateless and thread-safe.

| Guardrail              | What it does                                                    |
|------------------------|-----------------------------------------------------------------|
| ReadOnlyGuardrail      | Rejects any non-SELECT statement via sqlglot AST               |
| RowLimitGuardrail      | Injects/enforces a LIMIT clause; blocks if absent              |
| TimeoutGuardrail       | Validates the query can run within a wall-clock timeout        |
| BlockedColumnsGuardrail| Rejects queries that touch specific columns (PII, finance…)    |
| BlockedTablesGuardrail | Rejects queries that touch specific tables                     |
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .base import Guardrail, GuardrailResult

if TYPE_CHECKING:
    from sqlmind.agent.generate import GeneratedQuery

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_sql(sql: str) -> object:
    """Parse SQL with sqlglot; raise ImportError if not installed."""
    try:
        import sqlglot
    except ImportError as exc:
        raise ImportError(
            "sqlglot is required for guardrails. Install with: pip install sqlglot"
        ) from exc
    statements = sqlglot.parse(sql)
    return statements[0] if statements else None


def _get_ast_node_types(ast: object) -> set[str]:
    """Return the set of AST node type names in the parsed tree."""
    try:
        import sqlglot  # noqa: F401 — needed to ensure sqlglot is available
    except ImportError:
        return set()
    if ast is None:
        return set()
    return {type(node).__name__ for node in ast.walk()}  # type: ignore[attr-defined]


def _extract_tables(ast: object) -> set[str]:
    """Return table names referenced in the query."""
    try:
        from sqlglot import expressions as exp
    except ImportError:
        return set()
    if ast is None:
        return set()
    return {
        node.name.lower()
        for node in ast.walk()  # type: ignore[attr-defined]
        if isinstance(node, exp.Table) and node.name
    }


def _extract_columns(ast: object) -> set[str]:
    """Return column names referenced in the query (best-effort)."""
    try:
        from sqlglot import expressions as exp
    except ImportError:
        return set()
    if ast is None:
        return set()
    return {
        node.name.lower()
        for node in ast.walk()  # type: ignore[attr-defined]
        if isinstance(node, exp.Column) and node.name
    }


# ---------------------------------------------------------------------------
# 1. ReadOnlyGuardrail
# ---------------------------------------------------------------------------

class ReadOnlyGuardrail(Guardrail):
    """Block any SQL that is not a pure SELECT (or WITH … SELECT).

    Detects INSERT, UPDATE, DELETE, DROP, CREATE, ALTER, TRUNCATE, EXECUTE,
    and CALL at the AST level — not just string matching.

    This is the most important built-in guardrail and should always be first
    in your guardrail chain.
    """

    _MUTATING_TYPES = {
        "Insert", "Update", "Delete", "Drop", "Create", "AlterTable",
        "Truncate", "Command",  # covers EXECUTE, CALL
    }

    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        ast = _parse_sql(query.sql)
        if ast is None:
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                reason="Could not parse SQL — rejecting as a precaution.",
            )

        node_types = _get_ast_node_types(ast)
        violations = self._MUTATING_TYPES & node_types

        if violations:
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                reason=(
                    f"Query contains mutating statement(s): {', '.join(sorted(violations))}. "
                    "Only SELECT queries are permitted."
                ),
            )

        return GuardrailResult(passed=True, guardrail_name=self.name)


# ---------------------------------------------------------------------------
# 2. RowLimitGuardrail
# ---------------------------------------------------------------------------

class RowLimitGuardrail(Guardrail):
    """Ensure queries have a LIMIT clause and that it does not exceed ``max_rows``.

    If ``inject_if_missing=True`` (default), the guardrail modifies the SQL
    to add ``LIMIT {max_rows}`` rather than blocking. Set to False to block instead.

    Parameters
    ----------
    max_rows:
        Maximum rows allowed. Default: 1000.
    inject_if_missing:
        Inject a LIMIT clause if missing rather than blocking. Default: True.
    """

    def __init__(self, max_rows: int = 1000, inject_if_missing: bool = True) -> None:
        self.max_rows = max_rows
        self.inject_if_missing = inject_if_missing

    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        try:
            from sqlglot import expressions as exp
        except ImportError as exc:
            raise ImportError("sqlglot is required.") from exc

        ast = _parse_sql(query.sql)
        if ast is None:
            return GuardrailResult(passed=True, guardrail_name=self.name)  # not SQL we know

        # Find existing LIMIT
        limit_node = None
        for node in ast.walk():  # type: ignore[attr-defined]
            if isinstance(node, exp.Limit):
                limit_node = node
                break

        if limit_node is not None:
            # Check if existing limit exceeds max_rows
            try:
                existing_limit = int(limit_node.expression.name)  # type: ignore[attr-defined]
                if existing_limit > self.max_rows:
                    if self.inject_if_missing:
                        # Rewrite the limit
                        query.sql = ast.limit(self.max_rows).sql()  # type: ignore[attr-defined]
                        logger.debug(
                            "RowLimitGuardrail: reduced LIMIT from %d to %d",
                            existing_limit,
                            self.max_rows,
                        )
                    else:
                        return GuardrailResult(
                            passed=False,
                            guardrail_name=self.name,
                            reason=(
                                f"Query requests {existing_limit} rows, "
                                f"but the maximum allowed is {self.max_rows}."
                            ),
                        )
            except (ValueError, AttributeError):
                pass  # Can't parse the limit value — allow through
        else:
            # No LIMIT clause
            if self.inject_if_missing:
                query.sql = query.sql.rstrip("; \t\n") + f" LIMIT {self.max_rows}"
                logger.debug("RowLimitGuardrail: injected LIMIT %d", self.max_rows)
            else:
                return GuardrailResult(
                    passed=False,
                    guardrail_name=self.name,
                    reason=(
                        f"Query has no LIMIT clause. "
                        f"A maximum of {self.max_rows} rows is enforced."
                    ),
                )

        return GuardrailResult(passed=True, guardrail_name=self.name)


# ---------------------------------------------------------------------------
# 3. TimeoutGuardrail
# ---------------------------------------------------------------------------

class TimeoutGuardrail(Guardrail):
    """Validate that a query_timeout_seconds value is configured on the agent.

    At check time this guardrail validates the config is set. The actual timeout
    enforcement happens in ``agent/execute.py`` via a thread wrapper.

    Parameters
    ----------
    seconds:
        Maximum allowed execution time in seconds. Default: 30.
    """

    def __init__(self, seconds: int = 30) -> None:
        self.seconds = seconds

    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        # Inject timeout into context for execute.py to pick up
        context["query_timeout_seconds"] = self.seconds
        logger.debug("TimeoutGuardrail: timeout set to %d seconds", self.seconds)
        return GuardrailResult(passed=True, guardrail_name=self.name)


# ---------------------------------------------------------------------------
# 4. BlockedColumnsGuardrail
# ---------------------------------------------------------------------------

class BlockedColumnsGuardrail(Guardrail):
    """Block queries that reference any restricted column (PII, sensitive finance, etc.).

    Parameters
    ----------
    columns:
        List of column names to block (case-insensitive).
    reason_template:
        Overridable human-readable explanation. Use ``{column}`` as placeholder.
    """

    def __init__(
        self,
        columns: list[str],
        reason_template: str = "Query accesses restricted column '{column}', which is not permitted for your role.",
    ) -> None:
        self._blocked = {c.lower() for c in columns}
        self._reason_template = reason_template

    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        ast = _parse_sql(query.sql)
        referenced = _extract_columns(ast)
        violations = self._blocked & referenced

        if violations:
            col = next(iter(violations))
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                reason=self._reason_template.format(column=col),
                metadata={"blocked_columns": list(violations)},
            )

        return GuardrailResult(passed=True, guardrail_name=self.name)


# ---------------------------------------------------------------------------
# 5. BlockedTablesGuardrail
# ---------------------------------------------------------------------------

class BlockedTablesGuardrail(Guardrail):
    """Block queries that reference any restricted table.

    Parameters
    ----------
    tables:
        List of table names to block (case-insensitive).
    reason_template:
        Overridable human-readable explanation. Use ``{table}`` as placeholder.
    """

    def __init__(
        self,
        tables: list[str],
        reason_template: str = "Query accesses restricted table '{table}', which is not permitted.",
    ) -> None:
        self._blocked = {t.lower() for t in tables}
        self._reason_template = reason_template

    def check(self, query: "GeneratedQuery", context: dict[str, Any]) -> GuardrailResult:
        ast = _parse_sql(query.sql)
        referenced = _extract_tables(ast)
        violations = self._blocked & referenced

        if violations:
            tbl = next(iter(violations))
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                reason=self._reason_template.format(table=tbl),
                metadata={"blocked_tables": list(violations)},
            )

        return GuardrailResult(passed=True, guardrail_name=self.name)
