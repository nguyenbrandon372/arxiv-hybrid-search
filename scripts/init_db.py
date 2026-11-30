"""Apply SQL init/migration scripts to PostgreSQL."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import Settings
from app.db import apply_migrations


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply PostgreSQL/pgvector SQL migrations.")
    parser.add_argument(
        "--sql-dir",
        type=Path,
        default=None,
        help="Directory containing ordered *.sql files (default: Settings.sql_dir).",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    sql_dir = args.sql_dir or settings.sql_dir
    applied = apply_migrations(settings.database_url, sql_dir=sql_dir)
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database schema is already up to date.")


if __name__ == "__main__":
    main()
