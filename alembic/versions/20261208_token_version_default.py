"""Normalize the users.token_version column.

Revision ID: 20261208
Revises: 20261207
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261208"
down_revision: Union[str, None] = "20261207"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        sa.text("UPDATE users SET token_version = 0 WHERE token_version IS NULL")
    )
    with op.batch_alter_table("users") as batch_op:
        batch_op.alter_column(
            "token_version",
            existing_type=sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        )


def downgrade() -> None:
    with op.batch_alter_table("users") as batch_op:
        batch_op.alter_column(
            "token_version",
            existing_type=sa.Integer(),
            nullable=True,
            server_default=None,
        )
