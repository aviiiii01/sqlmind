"""
sqlmind.core.introspect
--------------------------
Schema extraction from a live database connection.

Introspects tables, columns, types, primary keys, foreign keys, and
produces a rich SchemaInfo that is injected into the LLM context for
every generation call.

Results are cached for ``SQLAgentConfig.schema_cache_ttl_seconds`` seconds
to avoid hammering the DB on every query.

Usage
-----
    from sqlmind.core import PostgresConnection, SchemaIntrospector

    conn = PostgresConnection(url="...")
    introspector = SchemaIntrospector(conn)
    schema = introspector.get_schema()
    print(schema.to_prompt_text())   # → formatted for LLM context
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ColumnInfo:
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False
    foreign_key: Optional[str] = None   # "referenced_table.referenced_column"
    description: Optional[str] = None  # injected from semantic layer


@dataclass
class TableInfo:
    name: str
    schema: str = "public"
    columns: list[ColumnInfo] = field(default_factory=list)
    row_count_estimate: Optional[int] = None
    description: Optional[str] = None  # injected from semantic layer

    def to_prompt_text(self, include_description: bool = True) -> str:
        """Format table info as a compact SQL schema comment for LLM context."""
        lines = []
        header = f"TABLE {self.schema}.{self.name}"
        if include_description and self.description:
            header += f"  -- {self.description}"
        lines.append(header)
        for col in self.columns:
            parts = [f"  {col.name}  {col.type}"]
            if col.primary_key:
                parts.append("PRIMARY KEY")
            if not col.nullable:
                parts.append("NOT NULL")
            if col.foreign_key:
                parts.append(f"REFERENCES {col.foreign_key}")
            if col.description:
                parts.append(f"-- {col.description}")
            lines.append(" ".join(parts))
        return "\n".join(lines)


@dataclass
class SchemaInfo:
    tables: list[TableInfo] = field(default_factory=list)
    database: str = ""

    def get_table(self, name: str) -> Optional[TableInfo]:
        for t in self.tables:
            if t.name == name:
                return t
        return None

    def to_prompt_text(self) -> str:
        """Full schema as text suitable for injection into an LLM system prompt."""
        sections = [f"-- Database: {self.database}", ""]
        for table in self.tables:
            sections.append(table.to_prompt_text())
            sections.append("")
        return "\n".join(sections)

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def filter_tables(self, names: list[str]) -> "SchemaInfo":
        """Return a new SchemaInfo containing only tables in `names`."""
        return SchemaInfo(
            tables=[t for t in self.tables if t.name in names],
            database=self.database,
        )


# ---------------------------------------------------------------------------
# Introspector
# ---------------------------------------------------------------------------

class SchemaIntrospector:
    """Introspects a live DB and returns a cached SchemaInfo.

    Parameters
    ----------
    connection:
        A sqlmind DatabaseConnection (Postgres or MySQL).
    ttl_seconds:
        Cache TTL. Set to 0 to disable caching. Default: 300.
    include_schemas:
        List of DB schema names to include. Default: ["public"] (Postgres) / [""] (MySQL).
    exclude_tables:
        Table names to exclude (e.g. internal migration tables).
    """

    def __init__(
        self,
        connection: object,
        ttl_seconds: int = 300,
        include_schemas: Optional[list[str]] = None,
        exclude_tables: Optional[list[str]] = None,
    ) -> None:
        self._connection = connection
        self._ttl = ttl_seconds
        self._include_schemas = include_schemas or ["public"]
        self._exclude_tables = set(exclude_tables or [])
        self._cache: Optional[SchemaInfo] = None
        self._cache_time: float = 0.0

    def get_schema(self, force_refresh: bool = False) -> SchemaInfo:
        """Return the schema, using cache if still valid."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._cache is not None
            and (self._ttl == 0 or now - self._cache_time < self._ttl)
        ):
            return self._cache

        logger.debug("Introspecting database schema…")
        schema = self._introspect()
        self._cache = schema
        self._cache_time = now
        logger.info(
            "Schema introspection complete: %d tables in %s",
            len(schema.tables),
            schema.database,
        )
        return schema

    def refresh(self) -> SchemaInfo:
        """Force a fresh introspection, ignoring cache."""
        return self.get_schema(force_refresh=True)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _introspect(self) -> SchemaInfo:
        from sqlalchemy import inspect, text

        engine = self._connection.engine  # type: ignore[attr-defined]
        insp = inspect(engine)

        # Determine database name
        with engine.connect() as raw_conn:
            try:
                db_name = raw_conn.execute(text("SELECT current_database()")).scalar()
            except Exception:  # noqa: BLE001
                db_name = str(engine.url.database or "unknown")

        tables: list[TableInfo] = []

        for schema_name in self._include_schemas:
            try:
                table_names = insp.get_table_names(schema=schema_name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not list tables for schema %r: %s", schema_name, exc)
                continue

            for tname in table_names:
                if tname in self._exclude_tables:
                    continue

                columns = self._get_columns(insp, tname, schema_name)
                row_count = self._estimate_row_count(engine, tname, schema_name)

                tables.append(
                    TableInfo(
                        name=tname,
                        schema=schema_name,
                        columns=columns,
                        row_count_estimate=row_count,
                    )
                )

        return SchemaInfo(tables=tables, database=str(db_name or ""))

    def _get_columns(self, insp: object, table: str, schema: str) -> list[ColumnInfo]:
        cols: list[ColumnInfo] = []

        try:
            raw_cols = insp.get_columns(table, schema=schema)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not introspect columns for %s.%s: %s", schema, table, exc)
            return cols

        try:
            pk_constraint = insp.get_pk_constraint(table, schema=schema)  # type: ignore[attr-defined]
            pk_cols: set[str] = set(pk_constraint.get("constrained_columns", []))
        except Exception:  # noqa: BLE001
            pk_cols = set()

        try:
            fk_list = insp.get_foreign_keys(table, schema=schema)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            fk_list = []

        # Map column → FK target
        fk_map: dict[str, str] = {}
        for fk in fk_list:
            for local_col, ref_col in zip(
                fk.get("constrained_columns", []),
                fk.get("referred_columns", []),
            ):
                ref_table = fk.get("referred_table", "")
                fk_map[local_col] = f"{ref_table}.{ref_col}"

        for col in raw_cols:
            name = col["name"]
            cols.append(
                ColumnInfo(
                    name=name,
                    type=str(col.get("type", "UNKNOWN")),
                    nullable=bool(col.get("nullable", True)),
                    primary_key=name in pk_cols,
                    foreign_key=fk_map.get(name),
                )
            )

        return cols

    def _estimate_row_count(self, engine: object, table: str, schema: str) -> Optional[int]:
        """Best-effort row count estimate (cheap stats query, not full scan)."""
        from sqlalchemy import text

        queries = [
            # PostgreSQL
            f"SELECT reltuples::BIGINT FROM pg_class WHERE relname = '{table}'",
            # Fallback
            f"SELECT COUNT(*) FROM {schema}.{table}",
        ]
        for q in queries:
            try:
                with engine.connect() as conn:  # type: ignore[attr-defined]
                    result = conn.execute(text(q)).scalar()
                    if result is not None and int(result) >= 0:
                        return int(result)
            except Exception:  # noqa: BLE001
                continue
        return None
