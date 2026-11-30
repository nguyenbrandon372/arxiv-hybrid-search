"""Database connection helpers and idempotent SQL migration runner."""

from __future__ import annotations

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector


def get_connection(
    database_url: str,
    *,
    register_pgvector: bool = True,
    autocommit: bool = False,
) -> psycopg.Connection:
    """Open a PostgreSQL connection and optionally register the pgvector adapter."""
    conn = psycopg.connect(database_url, autocommit=autocommit)
    if register_pgvector:
        register_vector(conn)
    return conn


def apply_migrations(database_url: str, sql_dir: Path = Path("sql")) -> list[str]:
    """Apply all unapplied sql/*.sql migration files in lexical order."""
    migration_files = sorted(Path(sql_dir).glob("*.sql"))
    if not migration_files:
        return []

    applied_now: list[str] = []
    with get_connection(database_url, register_pgvector=False) as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute("SELECT filename FROM schema_migrations")
            already_applied = {row[0] for row in cur.fetchall()}

        for sql_file in migration_files:
            if sql_file.name in already_applied:
                continue
            sql_text = sql_file.read_text(encoding="utf-8")
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_migrations (filename) VALUES (%s)",
                    (sql_file.name,),
                )
            applied_now.append(sql_file.name)

    return applied_now
