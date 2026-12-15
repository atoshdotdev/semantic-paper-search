from alembic import context
from sqlalchemy import create_engine, pool

from semantic_paper_search.config import Settings
from semantic_paper_search.models import Base

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=Settings.from_env().database_url,
        target_metadata=target_metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def migrate(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    if "connection" in context.config.attributes:
        migrate(context.config.attributes["connection"])
        return
    engine = create_engine(
        Settings.from_env().database_url,
        poolclass=pool.NullPool,
        connect_args={"connect_timeout": 3},
    )
    with engine.connect() as connection:
        migrate(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
