"""
sqlmind.semantic.metrics
---------------------------
Canonical metric definitions — the other half of the semantic layer.

Metrics go a step further than glossary terms: they provide the actual SQL
formula the LLM should use, rather than just a human-readable description.
This eliminates hallucinated metric definitions ("I'll compute MRR as...") and
ensures business-critical numbers are always computed consistently.

Usage
-----
::

    from sqlmind.semantic import MetricRegistry

    metrics = MetricRegistry()
    metrics.define(
        name="mrr",
        description="Monthly Recurring Revenue",
        formula="SELECT SUM(subscription_amount) FROM subscriptions WHERE billing_cycle = 'monthly'",
        unit="USD",
    )
    metrics.define(
        name="churn_rate",
        description="Percentage of customers who cancelled in the period",
        formula="SELECT COUNT(cancelled) * 100.0 / COUNT(*) FROM subscriptions WHERE period = :period",
        unit="percent",
    )

    print(metrics.to_prompt_text())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MetricDefinition:
    name: str
    description: str
    formula: str | None = None          # SQL formula or pattern
    unit: str | None = None             # "USD", "percent", "count", etc.
    aliases: list[str] = field(default_factory=list)   # alternative names
    tags: list[str] = field(default_factory=list)

    def to_prompt_text(self) -> str:
        parts = [f"- **{self.name}**: {self.description}"]
        if self.unit:
            parts[0] += f" (unit: {self.unit})"
        if self.aliases:
            parts.append(f"  Aliases: {', '.join(self.aliases)}")
        if self.formula:
            parts.append(f"  SQL: `{self.formula}`")
        return "\n".join(parts)


class MetricRegistry:
    """Registry of canonical metric definitions.

    Parameters
    ----------
    Initialized empty; populate via :meth:`define` or :meth:`from_yaml`.
    """

    def __init__(self) -> None:
        self._metrics: dict[str, MetricDefinition] = {}
        self._alias_map: dict[str, str] = {}  # alias → canonical name

    def define(
        self,
        name: str,
        description: str,
        formula: str | None = None,
        unit: str | None = None,
        aliases: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> "MetricRegistry":
        """Define a metric. Returns self for chaining."""
        metric = MetricDefinition(
            name=name,
            description=description,
            formula=formula,
            unit=unit,
            aliases=aliases or [],
            tags=tags or [],
        )
        self._metrics[name.lower()] = metric
        for alias in metric.aliases:
            self._alias_map[alias.lower()] = name.lower()
        logger.debug("Metric defined: %r", name)
        return self

    def get(self, name: str) -> MetricDefinition | None:
        """Retrieve by canonical name or alias."""
        key = name.lower()
        if key in self._metrics:
            return self._metrics[key]
        canonical = self._alias_map.get(key)
        return self._metrics.get(canonical) if canonical else None

    def all_metrics(self) -> list[MetricDefinition]:
        return list(self._metrics.values())

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MetricRegistry":
        """Load metrics from a YAML file.

        YAML format::

            mrr:
              description: "Monthly Recurring Revenue"
              formula: "SELECT SUM(amount) FROM subscriptions WHERE cycle='monthly'"
              unit: USD
              aliases: [monthly_recurring_revenue]

            churn_rate:
              description: "Customer churn rate"
              formula: "churned_count / total_count * 100"
              unit: percent
        """
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("pyyaml required: pip install pyyaml") from exc

        registry = cls()
        with open(path) as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        for name, defn in data.items():
            if isinstance(defn, dict):
                registry.define(
                    name=name,
                    description=defn.get("description", ""),
                    formula=defn.get("formula"),
                    unit=defn.get("unit"),
                    aliases=defn.get("aliases", []),
                    tags=defn.get("tags", []),
                )
        return registry

    def to_prompt_text(self) -> str:
        """Format all metrics for injection into the LLM system prompt."""
        metrics = self.all_metrics()
        if not metrics:
            return ""
        lines = ["## Canonical Metric Definitions", ""]
        for metric in metrics:
            lines.append(metric.to_prompt_text())
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._metrics)

    def __repr__(self) -> str:
        return f"MetricRegistry({list(self._metrics.keys())})"
