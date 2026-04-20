# ── Stage 1: build dependencies ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools needed by some packages (e.g. tiktoken compiles Rust)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user — never run as root in production
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --no-create-home appuser

WORKDIR /app

# Copy installed packages from builder (keeps final image lean)
COPY --from=builder /install /usr/local

# Copy application source only — .dockerignore keeps secrets and tests out
COPY src/       ./src/
COPY api/       ./api/
COPY config/    ./config/

# Azure App Service sets PORT env var; default to 8000 for local Docker runs
ENV PORT=8000 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Switch to non-root before exposing port
USER appuser

EXPOSE ${PORT}

# Gunicorn with Uvicorn workers — production-grade ASGI server
# Azure App Service expects the app to bind to 0.0.0.0:${PORT}
CMD ["sh", "-c", "gunicorn api.main:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers 2 \
    --bind 0.0.0.0:${PORT} \
    --timeout 120 \
    --access-logfile - \
    --error-logfile -"]