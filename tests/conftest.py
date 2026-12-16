import os
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from semantic_paper_search.graph import driver_lifetime, initialize_graph
from semantic_paper_search.graphrag.clients import get_neo4j, get_settings


@pytest.fixture
def graph(monkeypatch):
    uri = os.environ.get("INGESTION_TEST_NEO4J_URI")
    if not uri:
        pytest.skip("set INGESTION_TEST_NEO4J_URI to an empty disposable graph")
    monkeypatch.setenv("NEO4J_URI", uri)
    get_settings.cache_clear()
    with driver_lifetime():
        driver = get_neo4j()
        if driver.execute_query("MATCH (n) RETURN n LIMIT 1").records:
            pytest.fail("integration tests require an empty Neo4j database")
        initialize_graph()
        try:
            yield driver
        finally:
            driver.execute_query("MATCH (n) DETACH DELETE n")
            get_settings.cache_clear()


@pytest.fixture
def database(graph):
    url = os.environ.get("INGESTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set INGESTION_TEST_DATABASE_URL to a PostgreSQL database")
    schema = f"paper_test_{uuid4().hex}"
    admin = create_engine(url)
    with admin.begin() as connection:
        connection.execute(CreateSchema(schema))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as connection:
            config = Config("alembic.ini")
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield sessionmaker(engine)
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()
