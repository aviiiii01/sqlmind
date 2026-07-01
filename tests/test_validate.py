"""Tests for the SQL validator."""

from __future__ import annotations

import pytest
from sqlmind.agent.generate import GeneratedQuery
from sqlmind.agent.validate import SQLValidator


def _query(sql: str, confidence: float = 0.9) -> GeneratedQuery:
    return GeneratedQuery(sql=sql, explanation="test", confidence=confidence)


class TestSQLValidator:
    def test_valid_select(self):
        v = SQLValidator()
        result = v.validate(_query("SELECT id, name FROM users LIMIT 10"))
        assert result.valid

    def test_valid_cte(self):
        v = SQLValidator()
        result = v.validate(_query(
            "WITH monthly AS (SELECT DATE_TRUNC('month', created_at) AS mo, COUNT(*) AS cnt "
            "FROM users GROUP BY 1) SELECT * FROM monthly"
        ))
        assert result.valid

    def test_invalid_syntax(self):
        v = SQLValidator()
        result = v.validate(_query("SELECT FROM WHERE ;"))
        assert not result.valid
        assert len(result.errors) > 0

    def test_empty_sql(self):
        v = SQLValidator()
        result = v.validate(_query(""))
        assert not result.valid

    def test_rbac_blocks_restricted_table(self):
        v = SQLValidator(allowed_tables=["users", "orders"])
        result = v.validate(_query("SELECT * FROM audit_log"))
        assert not result.valid
        assert "audit_log" in result.error_summary

    def test_rbac_passes_allowed_table(self):
        v = SQLValidator(allowed_tables=["users", "orders"])
        result = v.validate(_query("SELECT id FROM users LIMIT 5"))
        assert result.valid

    def test_low_confidence_generates_warning_not_error(self):
        v = SQLValidator()
        result = v.validate(_query("SELECT * FROM users LIMIT 10", confidence=0.2))
        assert result.valid   # low confidence is a warning, not a block
        assert len(result.warnings) > 0
