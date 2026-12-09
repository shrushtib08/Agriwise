import os
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")

from .database import DATABASE_URL, Base
from . import models


def _migration_config(database_url: str) -> Config:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def _is_legacy_token_version_difference(difference: tuple) -> bool:
    return (
        len(difference) == 7
        and difference[0] == "modify_nullable"
        and difference[2] == "users"
        and difference[3] == "token_version"
        and difference[5] is True
        and difference[6] is False
    )


def upgrade_database(database_url: str | None = None) -> None:
    url = database_url or os.getenv("AGRIWISE_DATABASE_URL") or DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    migration_engine = create_engine(url, connect_args=connect_args)
    adopt_existing_schema = False

    try:
        with migration_engine.connect() as connection:
            table_names = set(inspect(connection).get_table_names())
            existing_tables = table_names - {"alembic_version"}
            current_revision = (
                MigrationContext.configure(connection).get_current_revision()
                if "alembic_version" in table_names else None
            )

            if existing_tables and current_revision is None:
                differences = compare_metadata(
                    MigrationContext.configure(connection),
                    Base.metadata,
                )
                changes = [
                    change
                    for difference in differences
                    for change in (difference if isinstance(difference, list) else [difference])
                ]
                if any(not _is_legacy_token_version_difference(item) for item in changes):
                    raise RuntimeError(
                        "Database schema differs from the application models; "
                        "migrations were not applied. Back up the database and "
                        "resolve the schema differences before starting AgriWise."
                    )
                adopt_existing_schema = True

        config = _migration_config(url)
        if adopt_existing_schema:
            command.stamp(config, "20261207")
        command.upgrade(config, "head")
    finally:
        migration_engine.dispose()


if __name__ == "__main__":
    upgrade_database()
    print("Database migrations are up to date.")
