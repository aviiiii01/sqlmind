"""
sqlmind.core.schema_index
-----------------------------
Embedding-based schema retrieval for large databases (100+ tables).

For small schemas (< 30 tables) the full schema is injected into the LLM context.
For large schemas this module embeds table/column descriptions and retrieves only
the most relevant subset per query, keeping the context window manageable.

Requires: pip install sqlmind[index]  (faiss-cpu + sentence-transformers)

Usage
-----
    from sqlmind.core.schema_index import SchemaIndex
    from sqlmind.core import PostgresConnection, SchemaIntrospector

    conn = PostgresConnection(url="...")
    schema = SchemaIntrospector(conn).get_schema()
    index = SchemaIndex(schema)
    index.build()

    relevant = index.retrieve("show me monthly revenue by product", top_k=8)
    # relevant → SchemaInfo with only the most relevant tables
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .introspect import SchemaInfo, TableInfo

logger = logging.getLogger(__name__)

# Number of tables below which we skip embedding and return all
_SMALL_SCHEMA_THRESHOLD = 30


class SchemaIndex:
    """Embedding-based schema retrieval.

    Embeds a textual description of each table (name + column names + descriptions)
    into a vector store and retrieves the most relevant tables for each query.

    Parameters
    ----------
    schema:
        The full SchemaInfo from SchemaIntrospector.
    model_name:
        Sentence-Transformers model for embeddings. Default: all-MiniLM-L6-v2 (fast, small).
    """

    def __init__(
        self,
        schema: "SchemaInfo",
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self._schema = schema
        self._model_name = model_name
        self._index: object = None     # faiss.IndexFlatL2
        self._table_map: list["TableInfo"] = []
        self._model: object = None

    def build(self) -> "SchemaIndex":
        """Build the embedding index from the current schema. Call once after introspection."""
        if len(self._schema.tables) <= _SMALL_SCHEMA_THRESHOLD:
            logger.debug(
                "Schema has %d tables (≤ %d); skipping index build.",
                len(self._schema.tables),
                _SMALL_SCHEMA_THRESHOLD,
            )
            return self

        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
            import faiss  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "Schema indexing requires: pip install sqlmind[index]"
            ) from exc

        logger.info("Building schema embedding index for %d tables…", len(self._schema.tables))

        self._model = SentenceTransformer(self._model_name)
        self._table_map = list(self._schema.tables)

        # Build text representation for each table
        texts = [self._table_to_text(t) for t in self._table_map]
        embeddings = self._model.encode(texts, show_progress_bar=False)  # type: ignore[attr-defined]
        embeddings = np.array(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(embeddings)  # type: ignore[attr-defined]

        logger.info("Schema index built (%d vectors, dim=%d).", len(texts), dim)
        return self

    def retrieve(self, query: str, top_k: int = 10) -> "SchemaInfo":
        """Return a filtered SchemaInfo with the most relevant tables for `query`.

        Falls back to the full schema if the index hasn't been built or the schema
        is small enough not to need it.
        """
        from .introspect import SchemaInfo

        if self._index is None:
            # Small schema or index not built — return everything
            return self._schema

        try:
            import numpy as np
        except ImportError:
            return self._schema

        query_emb = self._model.encode([query])  # type: ignore[attr-defined]
        query_emb = np.array(query_emb, dtype="float32")

        actual_k = min(top_k, len(self._table_map))
        _distances, indices = self._index.search(query_emb, actual_k)  # type: ignore[attr-defined]

        selected_tables = [self._table_map[i] for i in indices[0] if i >= 0]
        logger.debug(
            "Schema index retrieved %d/%d tables for query: %r",
            len(selected_tables),
            len(self._table_map),
            query[:60],
        )

        return SchemaInfo(tables=selected_tables, database=self._schema.database)

    @staticmethod
    def _table_to_text(table: "TableInfo") -> str:
        parts = [table.name]
        if table.description:
            parts.append(table.description)
        for col in table.columns:
            col_text = f"{col.name} {col.type}"
            if col.description:
                col_text += f" {col.description}"
            parts.append(col_text)
        return " ".join(parts)
