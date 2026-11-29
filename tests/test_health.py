from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from semantic_paper_search.database import get_db
from semantic_paper_search.main import app


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> Mock:
    session = Mock(spec=Session)
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: session)
    return session


def test_health_returns_ok_when_database_responds(db: Mock) -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert str(db.execute.call_args.args[0]) == "SELECT 1"


def test_health_returns_unavailable_when_database_fails(db: Mock) -> None:
    db.execute.side_effect = OperationalError(
        None, None, Exception("connection refused")
    )

    response = TestClient(app).get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
