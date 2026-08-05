# Deployment — Wealth Advisor Copilot

Target topology:

```
Internet ──► :443 Caddy (auto HTTPS)
                 └──► Streamlit :8501 (password-gated)
                          └──► uvicorn 127.0.0.1:8000   ← never exposed
                                   └──► SQLite on a Docker volume  ← persistent
```

The API needs no authentication of its own because it is unreachable from
outside the container. That property is load-bearing: the moment uvicorn binds
`0.0.0.0` or port 8000 is published, this deployment has an open API that can
spend your Gemini quota and export any PDF in the database.

---

## Part 0 — Rotate the Gemini key first

The current key has been shared in a zip archive. Adding `.gitignore` protects
future commits; it does nothing about a key that already left the machine.

1. Go to Google AI Studio → API keys.
2. Delete the existing key.
3. Create a new one, paste it into your local `.env`.
4. `git log --all --oneline -- .env` — if that returns anything, the key is in
   git history too and rewriting history is the only real fix.

Free-tier keys cost nothing when abused; you just get 429s, which `llm.py`
already handles. So this is about losing your demo quota to a stranger, not
about a bill. Rotate it anyway — it takes a minute.

---

## Part 1 — Four code changes

All four exist because the app is about to stop being `127.0.0.1`-only.

### 1.1 `backend/database.py` — configurable path + schema guard

Replace the path block:

```python
# --- before ---
db_folder = os.path.join(BASE_DIR, "database")
os.makedirs(db_folder, exist_ok=True)
DB_PATH = os.path.join(db_folder, "wealth.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"
```

```python
# --- after ---
# The database file location must be overridable. In a container the project
# directory lives in an image layer, so a rebuild would silently discard the
# audit trail -- the one artefact this application exists to produce. In
# deployment WEALTH_DB_PATH points at a mounted volume instead.
DB_PATH = os.getenv("WEALTH_DB_PATH") or os.path.join(
    BASE_DIR, "database", "wealth.db"
)
os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)

# A full SQLAlchemy URL wins outright, so moving to Postgres later is a config
# change rather than a code change.
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DB_PATH}"
```

Then add, at the end of the file:

```python
class SchemaOutOfDateError(RuntimeError):
    """An existing database is missing columns the current model declares."""


def ensure_schema() -> None:
    """Create missing tables, and refuse to start on a stale one.

    `create_all` creates missing *tables* but never alters existing ones. An
    older wealth.db therefore starts cleanly, accepts a request, spends a real
    API call generating a recommendation, and only then fails on INSERT with
    `table recommendations has no column named rule_status`.

    Locally the remedy was `del database\\wealth.db`. In deployment that
    remedy destroys the audit trail, so the failure has to move to startup
    where it is cheap and obvious.
    """
    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not inspector.has_table(table.name):
            continue  # create_all just made it; it is by definition current.

        present = {column["name"] for column in inspector.get_columns(table.name)}
        missing = sorted({column.name for column in table.columns} - present)

        if missing:
            raise SchemaOutOfDateError(
                f"The database at {DB_PATH} predates the current model: table "
                f"{table.name!r} is missing column(s) {', '.join(missing)}. "
                f"Migrate it, or move the file aside so a fresh one is "
                f"created -- but note that discarding it discards the audit "
                f"trail with it."
            )
```

Add `inspect` to the SQLAlchemy import at the top:

```python
from sqlalchemy import create_engine, inspect
```

### 1.2 `backend/main.py` — call it, and map database errors

Line 54:

```python
# --- before ---
Base.metadata.create_all(bind=engine)

# --- after ---
ensure_schema()
```

Update the import:

```python
from backend.database import Base, engine, ensure_schema, get_db
```

`Base` and `engine` may now be unused in `main.py` — check with pyright and
drop them from the import if so.

Add a handler beside the two existing ones:

```python
@app.exception_handler(SQLAlchemyError)
def handle_database_error(request: Request, exc: SQLAlchemyError):
    """Any unhandled database failure.

    The detail is deliberately generic: SQLAlchemy messages quote the failing
    SQL, which on a public URL is schema disclosure. The real error goes to
    the log.
    """
    logger.exception("Unhandled database error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "A database error occurred. The request was not saved."},
    )
```

with:

```python
import logging
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)
```

### 1.3 `backend/main.py` — daily generation cap

Only two endpoints create rows, and both generate: `POST /recommendations` and
`POST /recommendations/{id}/revise`. Capping row creation caps LLM spend,
because every other artefact is cached against a row that already exists.

```python
# Recommendations creatable per rolling 24 hours. 0 disables the cap.
# On the free Gemini tier this protects demo quota rather than money: without
# it, one person clicking Generate in a loop exhausts the day's requests and
# every subsequent call returns 429 mid-demo.
DAILY_GENERATION_CAP = int(os.getenv("DAILY_GENERATION_CAP", "0"))


def _check_generation_cap(db: Session) -> None:
    if DAILY_GENERATION_CAP <= 0:
        return

    since = utcnow() - timedelta(hours=24)
    used = (
        db.query(Recommendation)
        .filter(Recommendation.created_at >= since)
        .count()
    )
    if used >= DAILY_GENERATION_CAP:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily generation limit reached "
                f"({DAILY_GENERATION_CAP} in 24 hours). Existing "
                f"recommendations remain fully usable. Try again later."
            ),
        )
```

Call `_check_generation_cap(db)` as the first line of both `create_recommendation`
and `revise`, before any model call. Add `from datetime import timedelta` and
`import os`.

The frontend already surfaces 429 sensibly, since `llm.py`'s retry path
produces the same status.

Tests worth adding: cap of 1 blocks the second create; cap of 1 blocks a
revise; cap of 0 blocks nothing; a row older than 24h does not count.

### 1.4 `frontend/app.py` — configurable backend URL + password gate

Line 21:

```python
# --- before ---
API = "http://127.0.0.1:8000"

# --- after ---
# Overridable so the container can point elsewhere. The default keeps
# `streamlit run frontend/app.py` working exactly as before.
API = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
```

Add the gate immediately after `st.set_page_config(...)` and **before**
`st.title(...)` — `set_page_config` must be the first Streamlit call, and
nothing else should render before the gate:

```python
def _require_password() -> None:
    """Single shared password in front of the whole UI.

    This is a demo gate, not authentication: no accounts, no per-user audit
    attribution, no lockout. The README's "no authentication" limitation still
    stands -- this only ensures a stranger who finds the URL cannot spend the
    API quota or read client PDFs.

    Skipped entirely when APP_PASSWORD is unset, so local development is
    unaffected.
    """
    expected = os.getenv("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return

    st.title("💼 Wealth Advisor Copilot")
    st.caption("Enter the access password to continue.")
    entered = st.text_input("Password", type="password")

    if entered:
        # compare_digest, not ==, so response time does not leak how many
        # leading characters were correct.
        if hmac.compare_digest(entered, expected):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    st.stop()


_require_password()
```

with `import hmac` and `import os` at the top.

### 1.5 Verify

```
python -m pytest backend/ -q
python -m pyright backend/ frontend/
```

Then the test that actually matters — prove `ensure_schema()` does its job:

```
copy database\wealth.db database\wealth.db.bak
python -c "import sqlite3; c=sqlite3.connect(r'database\wealth.db'); c.execute('ALTER TABLE recommendations DROP COLUMN rule_status'); c.commit()"
uvicorn backend.main:app
```

It must refuse to start, naming `rule_status`. Restore the backup afterwards.
Before this change the server would have started, taken a request, and spent a
real API call before failing.

---

## Part 2 — Files to add

Place them exactly here; the compose file's relative paths depend on it.

```
wealth-advisor-copilot/
  docker-compose.yml        ← project root
  .env.example              ← project root
  .dockerignore             ← project root
  deploy/
    Dockerfile
    Caddyfile
    start.sh
```

`.dockerignore` (keeps the local database and your key out of the build
context — without it, `COPY` can bake `wealth.db` into the image):

```
.git
.env
.env.*
!.env.example
database/
__pycache__/
*.pyc
.pytest_cache/
.venv/
venv/
*.pdf
README.md
DEPLOY.md
```

`start.sh` must be executable. On Windows, git records the bit rather than the
filesystem:

```
git update-index --chmod=+x deploy/start.sh
```

Otherwise the container exits immediately with `permission denied`.

---

## Part 3 — Test the whole thing locally before touching AWS

This is the step that saves the most time. Every failure mode below is easier
to debug on your own machine than over SSH.

```
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

Put that in `.env` as `APP_PASSWORD`, and temporarily set
`SITE_ADDRESS=localhost`.

```
docker compose build
docker compose up
```

Watch for, in order: pip resolving without compiling pyarrow; `API is up.`;
Caddy reporting a certificate error for `localhost` (expected — it cannot
validate a private name). Then bypass Caddy just for this test:

```
docker compose run --rm --service-ports -p 8501:8501 app
```

Open `http://localhost:8501`. Confirm the password gate appears, then walk the
full flow: generate → explain → compliance → report → approve → PDF.

Then confirm persistence, which is the whole point of the volume:

```
docker compose down          # NOT down -v
docker compose up -d
```

Your history must still be there. If it is empty, `WEALTH_DB_PATH` is not
reaching the container and step 1.1 is not wired up correctly.

---

## Part 4 — AWS

### 4.1 Confirm what the account permits

```
aws sts get-caller-identity
aws ec2 describe-instances --max-items 1
```

`UnauthorizedOperation` on the second means EC2 is off the table — see 4.7.

### 4.2 Launch the instance

EC2 console → Launch instance.

| Setting | Value | Why |
|---|---|---|
| AMI | Ubuntu Server 24.04 LTS | Current Docker packages |
| Type | `t3.small` (2 GB) | `t3.micro` at 1 GB will OOM: Streamlit plus uvicorn plus Caddy is comfortably over 1 GB under load |
| Storage | 20 GB gp3 | Root volume; persists across stop/start |
| Key pair | Create one, or "Proceed without" if using SSM | |
| Public IP | Auto-assign **enabled** | |

Stop/start preserves the root volume. **Terminate destroys it** — including
the audit trail. If this needs to outlive the instance, snapshot the volume.

### 4.3 Security group

| Type | Port | Source | Note |
|---|---|---|---|
| HTTP | 80 | `0.0.0.0/0` | Required for Let's Encrypt validation |
| HTTPS | 443 | `0.0.0.0/0` | |
| SSH | 22 | **My IP only** | Or omit entirely and use SSM Session Manager |

Never add 8000 or 8501. If you find yourself opening 8501 to "test quickly",
that is the unauthenticated-and-unencrypted configuration this whole design
avoids — use an SSH tunnel instead:
`ssh -L 8501:localhost:8501 ubuntu@<ip>`.

### 4.4 Install Docker

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker ubuntu
```

Log out and back in for the group change to apply.

Add swap. A 2 GB instance building a Python image can run out of memory
mid-`pip install`, which surfaces as an unexplained `Killed`:

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 4.5 Hostname

Caddy needs a name that resolves to the instance before it can get a
certificate. Two options:

- **A cheap domain** — ~$3/year, an A record to the Elastic IP. The reliable
  choice.
- **`sslip.io`** — zero setup: `13-51-24-9.sslip.io` resolves to `13.51.24.9`.
  Free and instant. Caveat: it is a shared domain, so Let's Encrypt rate
  limits are shared across everyone using it. Usually fine, occasionally not,
  and there is nothing you can do when it is not.

Allocate an **Elastic IP** and associate it either way. A default public IP
changes on stop/start, and then the certificate no longer matches the name.

### 4.6 Deploy

```bash
git clone <your-repo> wealth-advisor-copilot
cd wealth-advisor-copilot
cp .env.example .env
nano .env      # GEMINI_API_KEY, APP_PASSWORD, SITE_ADDRESS, ACME_EMAIL
docker compose up -d --build
docker compose logs -f
```

Look for Caddy logging `certificate obtained successfully`. Then open
`https://<SITE_ADDRESS>`.

If the certificate fails: port 80 must be open and the DNS name must already
resolve. Check with `dig +short <SITE_ADDRESS>` from the instance.

### 4.7 If EC2 is not permitted

- **Lightsail** — a 2 GB instance is $12/month, includes a static IP, and the
  above works unchanged. Often permitted when EC2 is not.
- **App Runner / Fargate** — the filesystem is ephemeral, so the audit trail
  vanishes on every deploy. Only viable if you also set `DATABASE_URL` to a
  managed Postgres, which the 1.1 change makes possible but which you should
  test locally first.

---

## Part 5 — Update the README

Two claims in the current README become inaccurate on deployment and should be
corrected rather than quietly left:

- "No authentication. Every endpoint is open." Still true of the API, but the
  reason it is acceptable has changed: it is now unreachable rather than merely
  local. Say that precisely, and say that the Streamlit password is a single
  shared secret with no per-user attribution — so the audit trail records that
  *an* advisor approved, not *which* advisor.
- "Single-process SQLite; concurrent writes would need Postgres." Now a live
  constraint on a public URL rather than a theoretical one. Worth stating the
  expected concurrency (one or two demo users) explicitly.

---

## Costs

| Item | Monthly |
|---|---|
| `t3.small` on-demand | ~$15 |
| 20 GB gp3 | ~$1.60 |
| Elastic IP (while associated) | $0 |
| Gemini free tier | $0 |
| Domain | ~$0.25 |

Stop the instance when not demoing; you are billed for compute only while it
runs, and the volume persists. `docker compose down -v` is the only command
here that destroys data.