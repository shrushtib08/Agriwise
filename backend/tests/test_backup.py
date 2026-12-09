import shutil
import sqlite3

import pytest

from app.backup import create_sqlite_backup, sqlite_database_path, verify_sqlite_database


def test_backup_can_be_restored_and_verified(tmp_path):
    source = tmp_path / "agriwise.db"
    connection = sqlite3.connect(source)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE farmers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        connection.execute("INSERT INTO farmers (name) VALUES (?)", ("Test Farmer",))
        connection.commit()
    finally:
        connection.close()

    backup = create_sqlite_backup(source, tmp_path / "backups" / "agriwise-backup.sqlite3")
    verify_sqlite_database(backup)

    restored = tmp_path / "restored.db"
    shutil.copy2(backup, restored)
    verify_sqlite_database(restored)
    connection = sqlite3.connect(restored)
    try:
        rows = connection.execute("SELECT id, name FROM farmers").fetchall()
    finally:
        connection.close()

    assert rows == [(1, "Test Farmer")]


def test_backup_does_not_overwrite_an_existing_destination(tmp_path):
    source = tmp_path / "agriwise.db"
    connection = sqlite3.connect(source)
    connection.execute("CREATE TABLE farmers (id INTEGER PRIMARY KEY)")
    connection.close()
    destination = tmp_path / "backup.sqlite3"
    destination.write_text("keep existing backup", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Backup already exists"):
        create_sqlite_backup(source, destination)

    assert destination.read_text(encoding="utf-8") == "keep existing backup"


def test_sqlite_database_path_rejects_non_sqlite_urls():
    with pytest.raises(ValueError, match="SQLite only"):
        sqlite_database_path("postgresql://user:password@example.com/agriwise")


def test_sqlite_database_path_rejects_in_memory_databases():
    with pytest.raises(ValueError, match="on-disk"):
        sqlite_database_path("sqlite:///:memory:")
