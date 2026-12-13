FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends ffmpeg rubberband-cli libsndfile1 curl && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md .python-version ./
COPY config ./config
COPY packages ./packages

RUN uv sync --frozen --no-dev --group hub && \
    useradd --create-home --shell /usr/sbin/nologin appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["uv", "run", "--no-sync", "uvicorn", "packages.orchestrator.hub_gateway:app", "--host", "0.0.0.0", "--port", "8080"]
