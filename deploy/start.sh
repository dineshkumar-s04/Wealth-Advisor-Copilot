#!/usr/bin/env bash
#
# Launch the API on loopback, wait for it to answer, then hand the container's
# PID 1 to Streamlit.
#
# Two processes in one container is a compromise. The alternative -- two
# containers -- would require publishing the API on the compose network, and
# the API has no authentication of its own. Keeping it on 127.0.0.1 inside the
# same container is what makes "one password gate covers everything" true.

set -euo pipefail

cd /app

# --host 127.0.0.1 is load-bearing. Bind 0.0.0.0 here and the unauthenticated
# API becomes reachable from any other container on the compose network.
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 &
API_PID=$!

cleanup() {
  kill -TERM "$API_PID" 2>/dev/null || true
  wait "$API_PID" 2>/dev/null || true
}
trap cleanup TERM INT EXIT

# Wait for /health rather than sleeping a fixed interval. This is also where
# a misconfiguration surfaces: if ensure_schema() rejects a stale database,
# uvicorn exits here and the container fails fast with the reason in the log,
# instead of starting a UI that dies on the first click.
echo "waiting for API on 127.0.0.1:8000 ..."
for _ in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "API is up."
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "FATAL: the API process exited during startup. See the log above." >&2
    exit 1
  fi
  sleep 1
done

if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "FATAL: the API did not become healthy within 40s." >&2
  exit 1
fi

# Foreground process. If the API dies later, the HEALTHCHECK in the
# Dockerfile notices and Docker restarts the container.
exec streamlit run frontend/app.py \
  --server.address=0.0.0.0 \
  --server.port=8501 \
  --server.headless=true \
  --server.fileWatcherType=none \
  --browser.gatherUsageStats=false