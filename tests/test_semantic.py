"""Tests for semantic layer — Glossary and MetricRegistry."""

from __future__ import annotations

import os
import tempfile
import pytest
from sqlmind.semantic import Glossary, MetricRegistry


class TestGlossary:
    def test_from_dict(self):
        g = Glossary.from_dict({
            "amt_cents": "Revenue in USD cents.",
            "status": {"description": "User status", "tags": ["user"]},
        })
        assert len(g) == 2
        entry = g.get("amt_cents")
        assert entry is not None
        assert "cents" in entry.description

    def test_from_yaml(self, tmp_path):
        yaml_content = """
amt_cents: Revenue in USD cents.
status:
  description: User account status
  tags: [user, lifecycle]
"""
        p = tmp_path / "glossary.yaml"
        p.write_text(yaml_content)
        g = Glossary.from_yaml(str(p))
        assert len(g) == 2
        assert g.get("status") is not None

    def test_to_prompt_text(self):
        g = Glossary.from_dict({"mrr": "Monthly Recurring Revenue"})
        text = g.to_prompt_text()
        assert "mrr" in text
        assert "Monthly Recurring Revenue" in text

    def test_empty_glossary(self):
        g = Glossary()
        assert g.to_prompt_text() == ""

    def test_add_programmatically(self):
        g = Glossary()
        g.add("churn", "Users who cancelled their subscription")
        assert g.get("churn") is not None


class TestMetricRegistry:
    def test_define_and_get(self):
        r = MetricRegistry()
        r.define("mrr", "Monthly Recurring Revenue", formula="SUM(amount)", unit="USD")
        m = r.get("mrr")
        assert m is not None
        assert m.unit == "USD"

    def test_alias_lookup(self):
        r = MetricRegistry()
        r.define("mrr", "MRR", aliases=["monthly_recurring_revenue"])
        assert r.get("monthly_recurring_revenue") is not None

    def test_to_prompt_text(self):
        r = MetricRegistry()
        r.define("churn_rate", "Churn rate", formula="COUNT(churned)/COUNT(*)*100", unit="percent")
        text = r.to_prompt_text()
        assert "churn_rate" in text
        assert "percent" in text

    def test_from_yaml(self, tmp_path):
        yaml_content = """
mrr:
  description: Monthly Recurring Revenue
  formula: SUM(amount)
  unit: USD
  aliases: [monthly_recurring_revenue]
"""
        p = tmp_path / "metrics.yaml"
        p.write_text(yaml_content)
        r = MetricRegistry.from_yaml(str(p))
        assert r.get("mrr") is not None
        assert r.get("monthly_recurring_revenue") is not None
