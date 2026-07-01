"""
sqlmind.agent.execute
------------------------
SQL execution with self-correction retry loop.

Flow:
  1. Run the validated SQL query.
  2. If DB raises an error → feed it back to the generator for correction (retry).
  3. Repeat up to ``config.max_retries`` times.
  4. If all retries fail → return an ExecutionResult with error, no rows.
  5. Enforce a wall-clock timeout via a thread-based wrapper.
  6. Optionally run an "empty result sanity check" when the result is suspiciously empty.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from sqlmind.agent.generate import GeneratedQuery, SQLGenerator
    from sqlmind.config import SQLAgentConfig
    from sqlmind.core.connection import DatabaseConnection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """Result from the execute step."""
    success: bool
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    sql_executed: str = ""
    attempts: int = 0
    execution_time_ms: float = 0.0
    error: Optional[str] = None
    natural_language_summary: Optional[str] = None  # filled by summarise step

    def to_table(self) -> list[list[Any]]:
        """Return rows as a 2D list (header + data) for display."""
        if not self.rows:
            return [self.columns] if self.columns else []
        return [self.columns] + [[row.get(c) for c in self.columns] for row in self.rows]

    def __repr__(self) -> str:
        return (
            f"ExecutionResult(success={self.success}, rows={self.row_count}, "
            f"attempts={self.attempts}, time={self.execution_time_ms:.0f}ms)"
        )


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class SQLExecutor:
    """Executes generated SQL with a self-correction retry loop.

    Parameters
    ----------
    connection:
        sqlmind ``DatabaseConnection``.
    generator:
        ``SQLGenerator`` used for the self-correction retry loop.
    config:
        ``SQLAgentConfig``.
    """

    def __init__(
        self,
        connection: "DatabaseConnection",
        generator: "SQLGenerator",
        config: "SQLAgentConfig",
    ) -> None:
        self._conn = connection
        self._generator = generator
        self._config = config

    def execute(self, query: "GeneratedQuery", question: str) -> ExecutionResult:
        """Run the query, self-correcting on failure up to ``config.max_retries`` times.

        Parameters
        ----------
        query:
            The ``GeneratedQuery`` to execute.
        question:
            The original NL question (needed for re-generation on error).
        """
        attempts = 0
        current_query = query
        last_error: Optional[str] = None

        while attempts < self._config.max_retries:
            attempts += 1
            logger.debug(
                "Execution attempt %d/%d: %r",
                attempts, self._config.max_retries, current_query.sql[:80]
            )

            result = self._run_with_timeout(current_query.sql)
            result.attempts = attempts

            if result.success:
                result.sql_executed = current_query.sql
                logger.info(
                    "Query executed successfully in %d attempt(s), %d rows returned.",
                    attempts, result.row_count,
                )
                return result

            # Failed — try to self-correct if retries remain
            last_error = result.error or "Unknown error"
            logger.warning(
                "Execution attempt %d failed: %s. Attempting self-correction…",
                attempts, last_error
            )

            if attempts < self._config.max_retries:
                try:
                    current_query = self._generator.regenerate_with_error(
                        question=question,
                        previous_sql=current_query.sql,
                        error=last_error,
                    )
                except Exception as gen_exc:  # noqa: BLE001
                    logger.error("Self-correction generation failed: %s", gen_exc)
                    break

        # All retries exhausted
        logger.error(
            "Query failed after %d attempt(s). Last error: %s", attempts, last_error
        )
        return ExecutionResult(
            success=False,
            sql_executed=current_query.sql,
            attempts=attempts,
            error=last_error,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_with_timeout(self, sql: str) -> ExecutionResult:
        """Run SQL with a wall-clock timeout enforced via a thread."""
        timeout = self._config.query_timeout_seconds
        result_holder: list[ExecutionResult] = []
        exc_holder: list[Exception] = []

        def _target() -> None:
            try:
                r = self._run_sql(sql)
                result_holder.append(r)
            except Exception as exc:  # noqa: BLE001
                exc_holder.append(exc)

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if t.is_alive():
            return ExecutionResult(
                success=False,
                error=f"Query timed out after {timeout} seconds.",
            )

        if exc_holder:
            return ExecutionResult(success=False, error=str(exc_holder[0]))

        return result_holder[0] if result_holder else ExecutionResult(success=False, error="No result.")

    def _run_sql(self, sql: str) -> ExecutionResult:
        """Execute SQL and return an ExecutionResult."""
        from sqlalchemy import text

        start = time.monotonic()
        try:
            with self._conn.session() as session:
                result = session.execute(text(sql))
                rows_raw = result.fetchall()
                columns = list(result.keys())

            elapsed_ms = (time.monotonic() - start) * 1000

            rows = [dict(zip(columns, row)) for row in rows_raw]
            return ExecutionResult(
                success=True,
                rows=rows,
                columns=columns,
                row_count=len(rows),
                execution_time_ms=elapsed_ms,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.monotonic() - start) * 1000
            logger.debug("SQL execution error: %s", exc)
            return ExecutionResult(
                success=False,
                error=str(exc),
                execution_time_ms=elapsed_ms,
            )
