"""Schema guard and database configuration tests.

`create_all` creates missing *tables* but never alters existing ones. An older
wealth.db therefore starts cleanly, accepts a request, spends a real API call
generating a recommendation, and only then fails on INSERT with
`table recommendations has no column named rule_status`.

`ensure_schema()` moves that failure to startup. These tests pin that, because
the next person to add a column will not think to verify it by hand.

Run:  python -m pytest backend/test_database.py -v      (from the project root)
"""

import json
import os
import subprocess
import sys

os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.pool import StaticPool

import backend.database as database
import backend.models  # noqa: F401  -- registers Recommendation on Base.metadata
from backend.database import Base, SchemaOutOfDateError, ensure_schema


TABLE = "recommendations"


@pytest.fixture()
def engine(monkeypatch):
    """Point `ensure_schema` at a throwaway in-memory database.

    In-memory rather than a temp file, matching test_flow.py: Windows refuses
    to unlink a file the SQLAlchemy pool still holds open (WinError 32), and
    `:memory:` needs no teardown at all.

    StaticPool is required. By default SQLAlchemy opens a new connection per
    checkout, and every new connection to `:memory:` gets its OWN empty
    database -- so create_all would run against one and the inspection against
    another, and every test would spuriously pass.
    """
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # ensure_schema reads the module-level `engine`, so patch it there rather
    # than passing an argument -- keeps the production call site zero-argument.
    monkeypatch.setattr(database, "engine", test_engine)
    yield test_engine
    test_engine.dispose()


def _drop_column(engine, column: str) -> None:
    """Remove a column, simulating a database that predates the model.

    SQLite refuses to drop an indexed column ("error in index ... after drop
    column"), so any index covering it goes first. The index name is read from
    the inspector rather than hardcoded, so this keeps working if the naming
    convention changes.
    """
    index_names = [
        index["name"]
        for index in inspect(engine).get_indexes(TABLE)
        if column in index["column_names"] and index["name"]
    ]
    with engine.begin() as conn:
        for name in index_names:
            conn.execute(text(f'DROP INDEX "{name}"'))
        conn.execute(text(f'ALTER TABLE {TABLE} DROP COLUMN {column}'))


# =====================================================================
# Fresh and current databases
# =====================================================================

def test_creates_tables_on_a_fresh_database(engine):
    """The create_all behaviour ensure_schema replaced must be preserved."""
    assert not inspect(engine).has_table(TABLE)

    ensure_schema()

    assert inspect(engine).has_table(TABLE)


def test_is_idempotent(engine):
    """Called on every import, including reloads under --reload."""
    ensure_schema()
    ensure_schema()  # must not raise

    assert inspect(engine).has_table(TABLE)


# =====================================================================
# Stale databases
# =====================================================================

def test_raises_when_a_column_is_missing(engine):
    """The actual production failure: compliance columns added, old DB kept.

    Without the guard this database starts fine and fails later on INSERT,
    after a real API call has already been paid for.
    """
    ensure_schema()
    _drop_column(engine, "rule_status")

    with pytest.raises(SchemaOutOfDateError):
        ensure_schema()


def test_error_names_the_table_and_every_missing_column(engine):
    """The message is the entire remedy -- it must be actionable unread.

    A bare "schema mismatch" would send someone to `del wealth.db`, which is
    exactly the remedy that destroys the audit trail.
    """
    ensure_schema()
    _drop_column(engine, "rule_status")
    _drop_column(engine, "compliance_report")

    with pytest.raises(SchemaOutOfDateError) as excinfo:
        ensure_schema()

    message = str(excinfo.value)
    assert TABLE in message
    assert "rule_status" in message
    assert "compliance_report" in message


def test_extra_columns_are_tolerated(engine):
    """A column the model no longer declares does not break INSERT.

    Only *missing* columns do. Refusing to start over a leftover column would
    make the guard fire on databases that work perfectly well.
    """
    ensure_schema()
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {TABLE} ADD COLUMN legacy_note TEXT"))

    ensure_schema()  # must not raise


# =====================================================================
# Configuration overrides
# =====================================================================
# database.py resolves paths at import time, so these need a module imported
# with the environment already set.
#
# importlib.reload() must NOT be used for this. Reloading database.py
# re-executes `Base = declarative_base()`, producing a NEW Base whose metadata
# is empty -- while models.Recommendation stays registered on the OLD one.
# Every later test that calls Base.metadata.create_all() then creates no
# tables, and every query fails with "no such table: recommendations". Because
# pytest collects files alphabetically, test_database runs before test_flow,
# so this silently broke 25 tests in another file. Reloading a second time
# cannot undo it -- the original object is gone.
#
# A subprocess gets a genuinely fresh interpreter, so it cannot leak.

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_config(**env_overrides) -> dict:
    """Import backend.database in a fresh interpreter; report what it resolved.

    Pass a value of None to unset a variable rather than override it.
    """
    env = dict(os.environ)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, backend.database as d; "
            "print(json.dumps({'DB_PATH': d.DB_PATH, "
            "'DATABASE_URL': d.DATABASE_URL}))",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_wealth_db_path_overrides_the_default_location(tmp_path):
    """Required for Docker: the default puts the DB inside the image layer,
    where a rebuild would silently discard the audit trail."""
    target = tmp_path / "nested" / "wealth.db"

    config = _resolve_config(WEALTH_DB_PATH=str(target), DATABASE_URL=None)

    assert config["DB_PATH"] == str(target)
    assert config["DATABASE_URL"] == f"sqlite:///{target}"
    # The parent directory is created from DB_PATH's own parent, not a
    # hardcoded one, so an overridden nested path still works.
    assert target.parent.is_dir()


def test_default_location_is_used_when_unset(tmp_path):
    """Local development must be unaffected by the override existing."""
    config = _resolve_config(WEALTH_DB_PATH=None, DATABASE_URL=None)

    expected = os.path.join(PROJECT_ROOT, "database", "wealth.db")
    assert config["DB_PATH"] == expected


def test_database_url_wins_over_wealth_db_path(tmp_path):
    """The escape hatch for moving off SQLite entirely."""
    config = _resolve_config(
        WEALTH_DB_PATH=str(tmp_path / "ignored.db"),
        DATABASE_URL="sqlite:///./explicit.db",
    )

    assert config["DATABASE_URL"] == "sqlite:///./explicit.db"


def test_check_same_thread_is_only_passed_to_sqlite():
    """check_same_thread is a SQLite-only argument; any other driver raises
    TypeError on connect. Without this guard the DATABASE_URL escape hatch
    above would be unusable, which would make it worse than not existing.

    Tests the helper directly rather than building an engine: create_engine
    resolves the DBAPI eagerly, so a postgresql:// URL would require psycopg
    to be installed and the test would fail for an unrelated reason.
    """
    assert database._connect_args_for("sqlite:///wealth.db") == {
        "check_same_thread": False
    }
    assert database._connect_args_for("postgresql+psycopg://u:p@h/db") == {}
    assert database._connect_args_for("mysql+pymysql://u:p@h/db") == {}