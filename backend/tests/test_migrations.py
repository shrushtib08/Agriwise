import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Integer, create_engine, inspect, select, text
from sqlalchemy.orm import Session

from app.database import Base
from app.migrations import upgrade_database
from app.models import User


def _sqlite_url(path):
    return f"sqlite:///{path.as_posix()}"


def test_migration_creates_schema_on_empty_database(tmp_path):
    database_url = _sqlite_url(tmp_path / "fresh.db")

    upgrade_database(database_url)

    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            tables = set(inspect(connection).get_table_names())
            assert set(Base.metadata.tables).issubset(tables)
            assert MigrationContext.configure(connection).get_current_revision() == "20261208"
    finally:
        engine.dispose()


def test_migration_adopts_legacy_schema_without_losing_rows(tmp_path):
    database_url = _sqlite_url(tmp_path / "existing.db")
    engine = create_engine(database_url)
    Base.metadata.create_all(bind=engine)
    with engine.begin() as connection:
        operations = Operations(MigrationContext.configure(connection))
        with operations.batch_alter_table("users") as batch_op:
            batch_op.alter_column(
                "token_version",
                existing_type=Integer(),
                nullable=True,
            )
        connection.execute(text(
            "INSERT INTO users "
            "(name, email, password_hash, role, preferred_language, is_active, token_version, created_at) "
            "VALUES ('Existing Farmer', 'existing@example.com', 'test-hash', 'farmer', 'en', 1, NULL, CURRENT_TIMESTAMP)"
        ))

    upgrade_database(database_url)

    with Session(engine) as session:
        user = session.scalar(select(User).where(User.email == "existing@example.com"))
        assert user is not None
        assert user.token_version == 0
    with engine.connect() as connection:
        assert MigrationContext.configure(connection).get_current_revision() == "20261208"
    engine.dispose()


def test_migration_rejects_mismatched_existing_schema(tmp_path):
    database_url = _sqlite_url(tmp_path / "incomplete.db")
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY)"))

    with pytest.raises(RuntimeError, match="schema differs"):
        upgrade_database(database_url)

    assert "alembic_version" not in inspect(engine).get_table_names()
    engine.dispose()
