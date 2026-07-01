"""
sqlmind.agent.validate
-------------------------
Static SQL validation before execution.

Two validation layers:
1. **Syntax validation** — sqlglot parse; catches malformed SQL without touching the DB.
2. **RBAC scoping** — optional allowed-table list to prevent NL bypassing access control.

This step runs AFTER guardrails. Guardrails are policy-level (read-only, blocked columns);
validation is correctness-level (is this valid SQL? does it touch permitted tables?).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sqlmind.agent.generate import GeneratedQuery
    from sqlmind.config import SQLAgentConfig

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.valid

    @property
    def error_summary(self) -> str:
        return "; ".join(self.errors) if self.errors else ""


class SQLValidator:
    """Validates generated SQL before execution.

    Parameters
    ----------
    dialect:
        sqlglot dialect for parsing, e.g. ``"postgres"``, ``"mysql"``. Default: ``"postgres"``.
    allowed_tables:
        If set, any query touching tables NOT in this list will fail validation.
        This is the RBAC layer — prevents NL queries from bypassing access control.
    """

    def __init__(
        self,
        dialect: str = "postgres",
        allowed_tables: Optional[list[str]] = None,
    ) -> None:
        self._dialect = dialect
        self._allowed_tables: Optional[set[str]] = (
            {t.lower() for t in allowed_tables} if allowed_tables else None
        )

    def validate(self, query: "GeneratedQuery") -> ValidationResult:
        """Run all validation checks on the generated query.

        Returns a ``ValidationResult``. The executor should not run an invalid query.
        """
        errors: list[str] = []
        warnings: list[str] = []

        if not query.sql or not query.sql.strip():
            return ValidationResult(valid=False, errors=["SQL is empty."])

        # 1. Syntax validation
        ast, syntax_errors = self._check_syntax(query.sql)
        errors.extend(syntax_errors)

        if ast is not None:
            # 2. RBAC table scoping
            rbac_errors = self._check_rbac(ast)
            errors.extend(rbac_errors)

            # 3. Confidence warning (not an error, just informational)
            if query.confidence < 0.4:
                warnings.append(
                    f"Low confidence ({query.confidence:.2f}) — consider adding more context."
                )

        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _check_syntax(self, sql: str) -> tuple[object, list[str]]:
        """Parse with sqlglot. Returns (ast | None, errors)."""
        try:
            import sqlglot
        except ImportError as exc:
            raise ImportError("sqlglot is required: pip install sqlglot") from exc

        errors: list[str] = []
        try:
            statements = sqlglot.parse(sql, dialect=self._dialect, error_level=sqlglot.ErrorLevel.RAISE)
            if not statements:
                errors.append("SQL parsed to empty statement list.")
                return None, errors
            ast = statements[0]
            logger.debug("Syntax validation passed.")
            return ast, errors
        except sqlglot.errors.ParseError as exc:
            err_msg = f"SQL syntax error: {exc}"
            logger.debug(err_msg)
            errors.append(err_msg)
            return None, errors
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Unexpected parse error: {exc}")
            return None, errors

    def _check_rbac(self, ast: object) -> list[str]:
        """Check that all referenced tables are in the allowed set."""
        if self._allowed_tables is None:
            return []

        try:
            from sqlglot import expressions as exp
        except ImportError:
            return []

        referenced: set[str] = {
            node.name.lower()
            for node in ast.walk()  # type: ignore[attr-defined]
            if isinstance(node, exp.Table) and node.name
        }

        violations = referenced - self._allowed_tables
        if violations:
            return [
                f"Query accesses table(s) not permitted for your role: "
                f"{', '.join(sorted(violations))}. "
                f"Allowed: {', '.join(sorted(self._allowed_tables))}."
            ]
        return []
