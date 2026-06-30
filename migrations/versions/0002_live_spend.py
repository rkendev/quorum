"""live_spend: durable cumulative spend ledger for the live /answer path

Revision ID: 0002_live_spend
Revises: 0001_init
Create Date: 2026-06-30

One row per live generation request, holding its actual measured USD cost. The
running total (SUM(cost_usd)) is the demo budget the API checks before each live
call, persisted so a restart or redeploy does not reset it. Mirrors
quorum.api.spend.LiveSpend.
"""

from alembic import op
import sqlalchemy as sa

revision = "0002_live_spend"
down_revision = "0001_init"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "live_spend",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("question_key", sa.String(length=128), nullable=False),
        sa.Column("cost_usd", sa.Float(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("live_spend")
