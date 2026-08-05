# Wealth Advisor Copilot -- application image.
#
# Runs BOTH processes:
#   uvicorn   on 127.0.0.1:8000  -- loopback only, never published
#   streamlit on 0.0.0.0:8501    -- reachable from the compose network only
#
# Caddy is a separate service; it is the only thing that publishes ports.
#
# Python 3.13, not 3.14. Nothing in this project needs 3.14, and Streamlit
# pulls in pyarrow, which is historically the last dependency to publish
# wheels for a new interpreter. A missing wheel means pip tries to compile
# Arrow C++ inside the build -- a 20-minute failure for no benefit. If you
# want to match your local 3.14 exactly, change the tag and check the build
# log for "Building wheel for pyarrow".
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# curl is used by start.sh and by the healthcheck, nothing else.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so editing application code does not invalidate the
# pip layer on every rebuild.
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY deploy/start.sh /usr/local/bin/start.sh
RUN chmod +x /usr/local/bin/start.sh

# Run as a non-root user. /data is chowned to it here so the named volume
# inherits that ownership when Docker first creates it.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /data \
 && chown appuser:appuser /data /app
USER appuser

# The audit trail lives on the mounted volume, NOT in the image layer.
# Without this, `docker compose up --build` silently resets the database --
# which destroys precisely the record this application exists to produce.
ENV WEALTH_DB_PATH=/data/wealth.db \
    BACKEND_URL=http://127.0.0.1:8000

# Streamlit only. 8000 is deliberately absent: an exposed 8000 is an
# unauthenticated API.
EXPOSE 8501

# Probes the API, not the UI. Streamlit answers 200 even when the backend
# behind it is dead, so probing 8501 would report a healthy container that
# 500s on every click.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["/usr/local/bin/start.sh"]