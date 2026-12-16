"""Retire only the derived cache in this schema after a legacy reindex."""

from alembic import context, op

revision = "0003_neo4j_embeddings"
down_revision = "0002_minilm_cosine_index"


def upgrade() -> None:
    # The app runs migrations at startup. Require an explicit switch for old data.
    if context.get_x_argument(as_dictionary=True).get("retire_cache") == "yes":
        op.execute("""
            DO $$ BEGIN
              EXECUTE format('DROP TABLE IF EXISTS %I.paper_embeddings_minilm', current_schema());
            END $$
        """)
    else:
        op.execute("""
            DO $$ BEGIN
              IF to_regclass(format('%I.paper_embeddings_minilm', current_schema())) IS NOT NULL THEN
                RAISE EXCEPTION 'Legacy vector cache found. Back up, run paper-corpus reindex, then alembic -x retire_cache=yes upgrade head';
              END IF;
            END $$
        """)


def downgrade() -> None:
    # The revised baseline has no relational vector cache.
    pass
