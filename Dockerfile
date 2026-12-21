# NDR Rescue agent: single container (FastAPI + SQLite).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    DATABASE_PATH=/var/data/app.db

WORKDIR /app

# Dependencies first so code changes do not invalidate the layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root runtime user; the SQLite directory must be writable by it.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /var/data \
    && chown app:app /var/data

COPY app/ app/
COPY web/ web/
COPY config/ config/
COPY data/ data/
COPY eval/ eval/
COPY scripts/ scripts/
RUN chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz', timeout=4)" || exit 1

# Shell form so ${PORT} (set by Render/Heroku-style platforms) is expanded.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips="*"
