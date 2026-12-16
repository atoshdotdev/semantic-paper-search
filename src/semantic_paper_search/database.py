from collections.abc import Iterator
from functools import cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from semantic_paper_search.config import Settings


@cache
def session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        Settings.from_env().database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )
    return sessionmaker(bind=engine)


def get_db() -> Iterator[Session]:
    make_session = session_factory()
    with make_session() as session:
        yield session
