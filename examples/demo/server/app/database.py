"""Upgrade the demo database before the worker or HTTP routes can use it."""

from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncEngine

from actant.migrations import versions_path
from actant.runtime.stores.postgres import ACTANT_RUNTIME_METADATA, create_schema


async def migrate(engine: AsyncEngine) -> None:
    if engine.dialect.name == "sqlite":
        await create_schema(engine)
        return
    async with engine.begin() as connection:
        await connection.run_sync(_upgrade)


def _upgrade(connection: Connection) -> None:
    # Two reloads must not both try to adopt the same unversioned volume.
    connection.execute(text("SELECT pg_advisory_xact_lock(hashtext('actant-demo-migrations'))"))
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    config.set_main_option("path_separator", "os")
    config.set_main_option("version_locations", str(versions_path()))
    config.attributes["connection"] = connection
    context = MigrationContext.configure(connection, opts={"compare_server_default": True})
    if not context.get_current_heads():
        revision = _unversioned_revision(connection)
        if revision is not None:
            command.stamp(config, revision)
    command.upgrade(config, "heads")

    # Identification, stamp, DDL and validation share a transaction. No version
    # marker or partial upgrade survives if a layout fails to match.
    inspector = inspect(connection)
    if compare_metadata(context, ACTANT_RUNTIME_METADATA) or any(
        inspector.get_pk_constraint(table.name)["constrained_columns"]
        != list(table.primary_key.columns.keys())
        for table in ACTANT_RUNTIME_METADATA.tables.values()
    ):
        raise RuntimeError(
            "Unexpected Actant demo schema. Upgrade rolled back. Check the database URL and migration history."
        )


def _unversioned_revision(connection: Connection) -> str | None:
    """Identify layouts produced by the demo's old create_all startup."""
    inspector = inspect(connection)
    tables = set(inspector.get_table_names())
    if not tables.intersection(ACTANT_RUNTIME_METADATA.tables):
        return None

    # The old startup could add the receipts table to an older database
    # without adding any of the later columns to existing tables.
    for table, column, revision in (
        ("actant_runs", "position", "962b5b472b9e"),
        ("actant_messages", "position", "e6cf01ec67c1"),
        ("actant_sandboxes", "lease_id", "58c735c8432f"),
        ("actant_receipts", "key", "69db1792b415"),
        ("actant_threads", "sandbox_user", "2c17f5c373e8"),
        ("actant_messages", "cache_read_tokens", "a4f2c8e61b07"),
    ):
        if table in tables and any(c["name"] == column for c in inspector.get_columns(table)):
            return revision
    raise RuntimeError(
        "Unrecognized Actant demo database. Check its migration history before upgrading."
    )
