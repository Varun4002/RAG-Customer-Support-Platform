#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -f .venv/bin/uvicorn ]; then
  echo "Creating virtualenv and installing dependencies..."
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet -r requirements.txt
fi

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "ERROR: Ollama is not running on localhost:11434. Start it with: ollama serve" >&2
  exit 1
fi

echo "Starting NovaCart support bot on http://localhost:8000"
exec ./.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000