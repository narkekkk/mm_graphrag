"""Initial schema

Revision ID: 001
Revises: 
Create Date: 2024-12-01 00:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '001'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create competitors table
    op.create_table(
        'competitors',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('website', sa.String(512), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_competitors_name', 'competitors', ['name'])
    
    # Create creatives table
    op.create_table(
        'creatives',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('source', sa.String(50), nullable=False),
        sa.Column('source_url', sa.String(1024), nullable=True),
        sa.Column('file_path', sa.String(1024), nullable=False),
        sa.Column('file_name', sa.String(255), nullable=False),
        sa.Column('media_type', sa.String(20), nullable=False),
        sa.Column('duration_seconds', sa.Float(), nullable=True),
        sa.Column('width', sa.Integer(), nullable=True),
        sa.Column('height', sa.Integer(), nullable=True),
        sa.Column('file_size_bytes', sa.Integer(), nullable=True),
        sa.Column('status', sa.String(20), nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('processed_at', sa.DateTime(), nullable=True),
        sa.Column('competitor_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.ForeignKeyConstraint(['competitor_id'], ['competitors.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_creatives_status', 'creatives', ['status'])
    op.create_index('ix_creatives_media_type', 'creatives', ['media_type'])
    op.create_index('ix_creatives_competitor_id', 'creatives', ['competitor_id'])
    op.create_index('ix_creatives_created_at', 'creatives', ['created_at'])
    
    # Create assets table
    op.create_table(
        'assets',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('creative_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('asset_type', sa.String(50), nullable=False),
        sa.Column('raw_description', sa.Text(), nullable=False),
        sa.Column('normalized_tags', postgresql.ARRAY(sa.String()), nullable=False),
        sa.Column('embedding_id', sa.String(255), nullable=True),
        sa.Column('timestamp_start', sa.Float(), nullable=True),
        sa.Column('timestamp_end', sa.Float(), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['creative_id'], ['creatives.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_assets_creative_id', 'assets', ['creative_id'])
    op.create_index('ix_assets_asset_type', 'assets', ['asset_type'])
    op.create_index('ix_assets_normalized_tags', 'assets', ['normalized_tags'], postgresql_using='gin')
    
    # Create taxonomy_suggestions table
    op.create_table(
        'taxonomy_suggestions',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('category', sa.String(50), nullable=False),
        sa.Column('suggested_tag', sa.String(255), nullable=False),
        sa.Column('original_text', sa.Text(), nullable=False),
        sa.Column('occurrence_count', sa.Integer(), nullable=False),
        sa.Column('reviewed', sa.Boolean(), nullable=False),
        sa.Column('approved', sa.Boolean(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_taxonomy_suggestions_category', 'taxonomy_suggestions', ['category'])
    op.create_index('ix_taxonomy_suggestions_reviewed', 'taxonomy_suggestions', ['reviewed'])


def downgrade() -> None:
    op.drop_table('taxonomy_suggestions')
    op.drop_table('assets')
    op.drop_table('creatives')
    op.drop_table('competitors')

