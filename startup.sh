#!/bin/bash
# startup.sh
# ----------
# Azure App Service startup script.
# Set this as the startup command in App Service Configuration:
#   bash /home/site/wwwroot/startup.sh
#
# App Service sets PORT automatically. We default to 8000 for local runs.

set -e

PORT="${PORT:-8000}"

echo "Starting Document Q&A API on port $PORT"

exec gunicorn api.main:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers 2 \
  --bind "0.0.0.0:$PORT" \
  --timeout 120 \
  --access-logfile - \
  --error-logfile -