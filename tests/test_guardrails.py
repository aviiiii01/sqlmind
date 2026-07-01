"""Tests for the guardrail system."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from sqlmind.agent.generate import GeneratedQuery
from sqlmind.guardrails.base import Guardrail, GuardrailChain, GuardrailResult, GuardrailViolation
from sqlmind.guardrails.builtin import (
    ReadOnlyGuardrail,
    RowLimitGuardrail,
    BlockedColumnsGuardrail,
    BlockedTablesGuardrail,
    TimeoutGuardrail,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _query(sql: str, confidence: float = 0.9) -> GeneratedQuery:
    return GeneratedQuery(sql=sql, explanation="test", confidence=confidence)


CONTEXT: dict = {}


# ---------------------------------------------------------------------------
# ReadOnlyGuardrail
# ---------------------------------------------------------------------------

class TestReadOnlyGuardrail:
    def test_passes_select(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("SELECT id, name FROM users LIMIT 10"), CONTEXT)
        assert result.passed

    def test_passes_cte_select(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("WITH cte AS (SELECT 1) SELECT * FROM cte"), CONTEXT)
        assert result.passed

    def test_blocks_insert(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("INSERT INTO users (name) VALUES ('hacked')"), CONTEXT)
        assert not result.passed
        assert result.reason is not None and "Insert" in result.reason

    def test_blocks_delete(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("DELETE FROM orders WHERE id = 1"), CONTEXT)
        assert not result.passed

    def test_blocks_drop(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("DROP TABLE users"), CONTEXT)
        assert not result.passed

    def test_blocks_update(self):
        g = ReadOnlyGuardrail()
        result = g.check(_query("UPDATE users SET name = 'foo' WHERE id = 1"), CONTEXT)
        assert not result.passed


# ---------------------------------------------------------------------------
# RowLimitGuardrail
# ---------------------------------------------------------------------------

class TestRowLimitGuardrail:
    def test_injects_limit_when_missing(self):
        g = RowLimitGuardrail(max_rows=100)
        q = _query("SELECT * FROM users")
        result = g.check(q, CONTEXT)
        assert result.passed
        assert "LIMIT 100" in q.sql.upper()

    def test_passes_when_limit_ok(self):
        g = RowLimitGuardrail(max_rows=100)
        q = _query("SELECT * FROM users LIMIT 50")
        result = g.check(q, CONTEXT)
        assert result.passed

    def test_blocks_when_inject_false_and_no_limit(self):
        g = RowLimitGuardrail(max_rows=100, inject_if_missing=False)
        result = g.check(_query("SELECT * FROM users"), CONTEXT)
        assert not result.passed
        assert result.reason is not None and "LIMIT" in result.reason.upper()


# ---------------------------------------------------------------------------
# BlockedColumnsGuardrail
# ---------------------------------------------------------------------------

class TestBlockedColumnsGuardrail:
    def test_blocks_sensitive_column(self):
        g = BlockedColumnsGuardrail(columns=["ssn", "password_hash"])
        result = g.check(
            _query("SELECT id, ssn FROM users WHERE active = 1"), CONTEXT
        )
        assert not result.passed
        assert result.reason is not None and "ssn" in result.reason.lower()

    def test_passes_safe_columns(self):
        g = BlockedColumnsGuardrail(columns=["ssn", "password_hash"])
        result = g.check(
            _query("SELECT id, name, email FROM users"), CONTEXT
        )
        assert result.passed

    def test_case_insensitive(self):
        g = BlockedColumnsGuardrail(columns=["SSN"])
        result = g.check(_query("SELECT ssn FROM users"), CONTEXT)
        assert not result.passed


# ---------------------------------------------------------------------------
# BlockedTablesGuardrail
# ---------------------------------------------------------------------------

class TestBlockedTablesGuardrail:
    def test_blocks_restricted_table(self):
        g = BlockedTablesGuardrail(tables=["audit_log", "internal_secrets"])
        result = g.check(
            _query("SELECT * FROM audit_log WHERE user_id = 1"), CONTEXT
        )
        assert not result.passed

    def test_passes_allowed_table(self):
        g = BlockedTablesGuardrail(tables=["audit_log"])
        result = g.check(_query("SELECT * FROM users LIMIT 10"), CONTEXT)
        assert result.passed


# ---------------------------------------------------------------------------
# TimeoutGuardrail
# ---------------------------------------------------------------------------

class TestTimeoutGuardrail:
    def test_injects_timeout_into_context(self):
        g = TimeoutGuardrail(seconds=15)
        ctx = {}
        result = g.check(_query("SELECT 1"), ctx)
        assert result.passed
        assert ctx["query_timeout_seconds"] == 15


# ---------------------------------------------------------------------------
# GuardrailChain
# ---------------------------------------------------------------------------

class TestGuardrailChain:
    def test_passes_all(self):
        chain = GuardrailChain([ReadOnlyGuardrail(), RowLimitGuardrail(100)])
        result = chain.run(_query("SELECT id FROM users LIMIT 10"), CONTEXT)
        assert result.passed

    def test_fails_on_first_violation(self):
        chain = GuardrailChain([ReadOnlyGuardrail(), RowLimitGuardrail(100)])
        with pytest.raises(GuardrailViolation):
            chain.run(_query("DELETE FROM users"), CONTEXT)

    def test_returns_result_when_raise_false(self):
        chain = GuardrailChain([ReadOnlyGuardrail()], raise_on_violation=False)
        result = chain.run(_query("INSERT INTO t VALUES (1)"), CONTEXT)
        assert not result.passed

    def test_custom_guardrail(self):
        class AlwaysBlock(Guardrail):
            def check(self, query, context):
                return GuardrailResult(passed=False, guardrail_name=self.name, reason="Always blocked")

        chain = GuardrailChain([AlwaysBlock()], raise_on_violation=False)
        result = chain.run(_query("SELECT 1"), CONTEXT)
        assert not result.passed
        assert result.reason is not None and "Always blocked" in result.reason
