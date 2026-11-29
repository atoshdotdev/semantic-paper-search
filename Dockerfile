FROM python:3.13-slim-bookworm

RUN pip install --no-cache-dir uv==0.12.19

ENV UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home app
WORKDIR /app
RUN chown app:app /app
USER app
RUN mkdir -p /app/.cache/huggingface

COPY --chown=app:app pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project

COPY --chown=app:app src ./src
RUN uv sync --locked

COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app tests ./tests

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn semantic_paper_search.main:app --host 0.0.0.0 --port 8000"]
