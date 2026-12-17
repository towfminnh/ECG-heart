FROM ghcr.io/astral-sh/uv:0.12.15 AS uv

FROM python:3.13.15-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache \
    && mkdir -p /var/lib/cardiovision \
    && chown 10001:10001 /var/lib/cardiovision
COPY cardiovision/ ./cardiovision/
COPY docs/evidence/fold10.json docs/evidence/fold10-case.json ./docs/evidence/
USER 10001:10001
EXPOSE 8000
CMD [".venv/bin/python", "-m", "uvicorn", "cardiovision.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-proxy-headers"]
