import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from semantic_paper_search.models import Base


@pytest.fixture
def database():
    url = os.environ.get("INGESTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip(
            "set INGESTION_TEST_DATABASE_URL to a PostgreSQL database with pgvector"
        )
    schema = f"paper_test_{uuid4().hex}"
    admin = create_engine(url)
    with admin.begin() as connection:
        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        )
        connection.execute(CreateSchema(schema))
    engine = create_engine(
        url, connect_args={"options": f"-csearch_path={schema},public"}
    )
    try:
        Base.metadata.create_all(engine, checkfirst=False)
        yield sessionmaker(engine)
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()
