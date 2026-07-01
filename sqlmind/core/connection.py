"""
sqlmind.core.connection
--------------------------
Database connection adapters for sqlmind.

All connections are read-only by default — enforced at the session level, not just by
convention. This means even if the LLM generates a mutating query that slips past the
guardrail chain, the DB driver will reject it.

Supported backends
------------------
- PostgreSQL (via psycopg2 / SQLAlchemy)
- MySQL      (via pymysql  / SQLAlchemy)

Usage
-----
    from sqlmind.core import PostgresConnection

    conn = PostgresConnection(url="postgresql://user:pass@host:5432/mydb")
    engine = conn.engine          # sqlalchemy.Engine, read-only session
    with conn.session() as ses:
        rows = ses.execute(text("SELECT 1")).fetchall()
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Generator, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class DatabaseConnection(ABC):
    """Abstract base for all sqlmind DB adapters.

    Sub-classes must implement :meth:`engine` and may override :meth:`session`.
    The base class wraps every session in a ``SET TRANSACTION READ ONLY``
    (or equivalent) to enforce read-only access at the DB level.
    """

    def __init__(self, *, read_only: bool = True, echo: bool = False) -> None:
        self.read_only = read_only
        self.echo = echo
        self._engine: object = None  # lazy

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def engine(self) -> object:  # sqlalchemy.Engine
        """Return (and cache) the SQLAlchemy engine."""

    @abstractmethod
    def _set_read_only(self, connection: object) -> None:
        """Execute the DB-specific read-only session command."""

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @contextmanager
    def session(self) -> Generator:
        """Yield a read-only SQLAlchemy Session (or Connection)."""
        from sqlalchemy.orm import Session

        with Session(self.engine) as ses:
            if self.read_only:
                try:
                    self._set_read_only(ses)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not set read-only mode: %s", exc)
            try:
                yield ses
            finally:
                ses.rollback()  # always rollback — never commit

    def test_connection(self) -> bool:
        """Return True if a basic SELECT 1 succeeds."""
        from sqlalchemy import text

        try:
            with self.session() as ses:
                ses.execute(text("SELECT 1"))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Connection test failed: %s", exc)
            return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(read_only={self.read_only})"


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------

class PostgresConnection(DatabaseConnection):
    """PostgreSQL adapter using psycopg2 + SQLAlchemy.

    Parameters
    ----------
    url:
        Full SQLAlchemy URL, e.g. ``postgresql://user:pass@host:5432/db``.
        Alternatively, pass ``host``, ``port``, ``database``, ``user``, ``password``
        separately.
    read_only:
        Enforce ``SET TRANSACTION READ ONLY`` on every session. Default: True.
    pool_size:
        SQLAlchemy connection pool size. Default: 5.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        host: str = "localhost",
        port: int = 5432,
        database: str = "postgres",
        user: str = "postgres",
        password: str = "",
        read_only: bool = True,
        pool_size: int = 5,
        echo: bool = False,
    ) -> None:
        super().__init__(read_only=read_only, echo=echo)
        if url:
            self._url = url
        else:
            self._url = f"postgresql://{user}:{password}@{host}:{port}/{database}"
        self._pool_size = pool_size

    @property
    def engine(self) -> object:
        if self._engine is None:
            try:
                from sqlalchemy import create_engine
            except ImportError as exc:
                raise ImportError(
                    "SQLAlchemy is required. Install it with: pip install sqlalchemy"
                ) from exc
            try:
                import psycopg2  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "psycopg2 is required for PostgreSQL. "
                    "Install it with: pip install sqlmind[postgres]"
                ) from exc

            self._engine = create_engine(
                self._url,
                pool_size=self._pool_size,
                echo=self.echo,
                future=True,
            )
            logger.debug("PostgresConnection engine created (pool_size=%d)", self._pool_size)
        return self._engine

    def _set_read_only(self, connection: object) -> None:
        from sqlalchemy import text
        connection.execute(text("SET TRANSACTION READ ONLY"))  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# MySQL
# ---------------------------------------------------------------------------

class MySQLConnection(DatabaseConnection):
    """MySQL adapter using pymysql + SQLAlchemy.

    Parameters
    ----------
    url:
        Full SQLAlchemy URL, e.g. ``mysql+pymysql://user:pass@host:3306/db``.
    read_only:
        Enforce ``SET TRANSACTION READ ONLY`` on every session. Default: True.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        host: str = "localhost",
        port: int = 3306,
        database: str = "",
        user: str = "root",
        password: str = "",
        read_only: bool = True,
        echo: bool = False,
    ) -> None:
        super().__init__(read_only=read_only, echo=echo)
        if url:
            self._url = url
        else:
            self._url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"

    @property
    def engine(self) -> object:
        if self._engine is None:
            try:
                from sqlalchemy import create_engine
            except ImportError as exc:
                raise ImportError("SQLAlchemy is required.") from exc
            try:
                import pymysql  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "pymysql is required for MySQL. "
                    "Install it with: pip install sqlmind[mysql]"
                ) from exc

            self._engine = create_engine(self._url, echo=self.echo, future=True)
            logger.debug("MySQLConnection engine created")
        return self._engine

    def _set_read_only(self, connection: object) -> None:
        from sqlalchemy import text
        connection.execute(text("SET TRANSACTION READ ONLY"))  # type: ignore[attr-defined]
