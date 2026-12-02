#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

if [ ! -d "frontend/dist" ] && [ -d "frontend/node_modules" ]; then
  echo "Building React frontend..."
  (cd frontend && npm run build)
fi

echo "Starting SAGE 2.0 on http://127.0.0.1:8000"
exec uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
