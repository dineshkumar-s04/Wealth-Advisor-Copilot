from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker, declarative_base
import os

# Get the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.getenv("WEALTH_DB_PATH") or os.path.join(
    BASE_DIR, "database", "wealth.db"
)
os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DB_PATH}"


def _connect_args_for(url: str) -> dict:
    """check_same_thread is SQLite-only; other drivers raise TypeError."""
    return {"check_same_thread": False} if url.startswith("sqlite") else {}


engine = create_engine(DATABASE_URL, connect_args=_connect_args_for(DATABASE_URL))
# change rather than a code change.
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DB_PATH}"

# check_same_thread is a SQLite-only argument; passing it to any other driver
# raises TypeError on connect. Guarded so DATABASE_URL can point elsewhere.
_connect_args = (
    {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def get_db():
    """FastAPI dependency yielding a session that always closes.

    The previous pattern (`db = SessionLocal()` ... `db.close()`) leaked the
    connection whenever anything between those two lines raised. The
    try/finally here guarantees cleanup on the error path too.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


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
    where it is cheap, obvious, and costs no API quota.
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