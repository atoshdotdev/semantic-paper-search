"""Add an HNSW cosine index for MiniLM vectors."""

from alembic import op

revision = "0002_minilm_cosine_index"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_paper_embeddings_minilm_cosine",
        "paper_embeddings_minilm",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index(
        "ix_paper_embeddings_minilm_cosine", table_name="paper_embeddings_minilm"
    )
