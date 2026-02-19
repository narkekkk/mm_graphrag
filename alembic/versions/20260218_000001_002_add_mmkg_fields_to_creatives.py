"""Add MMKG rollout fields to creatives

Revision ID: 002
Revises: 001
Create Date: 2026-02-18 00:00:01
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "002"
down_revision: Union[str, None] = "001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("creatives", sa.Column("pipeline_version", sa.String(length=50), nullable=True))
    op.add_column("creatives", sa.Column("mmkg_status", sa.String(length=30), nullable=True))
    op.add_column("creatives", sa.Column("mmkg_indexed_at", sa.DateTime(), nullable=True))
    op.add_column("creatives", sa.Column("mmkg_quality_score", sa.Float(), nullable=True))

    op.create_index("ix_creatives_mmkg_status", "creatives", ["mmkg_status"])
    op.create_index("ix_creatives_pipeline_version", "creatives", ["pipeline_version"])


def downgrade() -> None:
    op.drop_index("ix_creatives_pipeline_version", table_name="creatives")
    op.drop_index("ix_creatives_mmkg_status", table_name="creatives")

    op.drop_column("creatives", "mmkg_quality_score")
    op.drop_column("creatives", "mmkg_indexed_at")
    op.drop_column("creatives", "mmkg_status")
    op.drop_column("creatives", "pipeline_version")
