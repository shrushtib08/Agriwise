"""Create and verify consistent SQLite backups."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import tempfile

from dotenv import load_dotenv
from sqlalchemy.engine import make_url

BACKEND_DIR = Path(__file__).resolve().parents[1]
BACKUP_DIR = BACKEND_DIR / "backups"
load_dotenv(BACKEND_DIR / ".env")

from .database import DATABASE_URL


def sqlite_database_path(database_url: str) -> Path:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        raise ValueError("Automatic backups support SQLite only; use the database vendor's backup tool.")
    if url.database in (None, "", ":memory:") or url.query.get("mode") == "memory":
        raise ValueError("An on-disk SQLite database is required for backups.")
    return Path(url.database)


def verify_sqlite_database(database_path: Path) -> None:
    if not database_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {database_path}")
    connection = sqlite3.connect(database_path, timeout=30)
    try:
        result = connection.execute("PRAGMA integrity_check").fetchone()
    finally:
        connection.close()
    if result != ("ok",):
        raise sqlite3.DatabaseError(f"SQLite integrity check failed for: {database_path}")


def create_sqlite_backup(source_path: Path, destination_path: Path) -> Path:
    source_path = source_path.resolve()
    destination_path = destination_path.resolve()
    if source_path == destination_path:
        raise ValueError("Backup destination must differ from the live database.")
    if not source_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {source_path}")
    if destination_path.exists():
        raise FileExistsError(f"Backup already exists: {destination_path}")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.",
        suffix=".tmp",
        dir=destination_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        source = sqlite3.connect(source_path, timeout=30)
        try:
            target = sqlite3.connect(temporary_path, timeout=30)
            try:
                source.backup(target)
            finally:
                target.close()
        finally:
            source.close()

        verify_sqlite_database(temporary_path)
        if destination_path.exists():
            raise FileExistsError(f"Backup already exists: {destination_path}")
        temporary_path.replace(destination_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or verify an SQLite database backup.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKUP_DIR,
        help=f"Backup directory (default: {BACKUP_DIR})",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        help="Run SQLite integrity_check on an existing backup instead of creating one.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        try:
            verify_sqlite_database(args.verify)
        except (FileNotFoundError, sqlite3.DatabaseError) as error:
            parser.error(str(error))
        print(f"SQLite backup is healthy: {args.verify}")
        return 0

    try:
        source_path = sqlite_database_path(DATABASE_URL)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        destination_path = args.output_dir / f"agriwise-{timestamp}.sqlite3"
        backup_path = create_sqlite_backup(source_path, destination_path)
    except (FileNotFoundError, FileExistsError, ValueError, sqlite3.DatabaseError) as error:
        parser.error(str(error))

    print(f"SQLite backup created and verified: {backup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
