"""SQLAlchemy schema for Actant's queryable runtime projections.

Temporal owns coordination. These tables expose thread, run, transcript, and
tool-call state to applications without replaying workflow history.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Dialect,
    Double,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from actant.infra.blocks import BLOCKS, Block
from actant.core import JSONValue
from actant.infra.sandbox.postgres import SANDBOX_METADATA


class ActantRuntimeBase(DeclarativeBase):
    pass


class ActantReceiptModel(ActantRuntimeBase):
    """Thread-owned work and decisions that can outlive a run or workflow."""

    __tablename__ = "actant_receipts"

    agent_id: Mapped[str] = mapped_column(Text, primary_key=True)
    thread_id: Mapped[str] = mapped_column(Text, primary_key=True)
    kind: Mapped[str] = mapped_column(Text, primary_key=True)
    key: Mapped[str] = mapped_column(Text, primary_key=True)
    position: Mapped[int] = mapped_column(BigInteger)
    state: Mapped[str] = mapped_column(Text)
    data: Mapped[dict[str, object]] = mapped_column(JSONB)
    scope: Mapped[str] = mapped_column(Text)
    ready_at: Mapped[float | None] = mapped_column(Double)

    __table_args__ = (
        Index("ix_actant_receipts_order", "agent_id", "thread_id", "kind", "state", "position"),
        Index("ix_actant_receipts_due", "kind", "scope", "ready_at"),
    )


class BlocksJSONB(TypeDecorator[list[Block]]):
    """JSONB holding :data:`~actant.infra.blocks.Block` lists, validated on every write and read."""

    impl = JSONB
    cache_ok = True

    def process_bind_param(self, value: list[Block] | None, dialect: Dialect) -> JSONValue:
        return (
            None
            if value is None
            else BLOCKS.dump_python(BLOCKS.validate_python(value), mode="json")
        )

    def process_result_value(self, value: object, dialect: Dialect) -> list[Block] | None:
        return None if value is None else BLOCKS.validate_python(value)


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        if connection.dialect.name == "sqlite":
            await connection.run_sync(_upgrade_sqlite)
        await connection.run_sync(ACTANT_RUNTIME_METADATA.create_all)


def _upgrade_sqlite(connection: Connection) -> None:
    """Extend older local workspaces. Serialize inspection with concurrent initializers."""
    driver = connection.connection.driver_connection
    if not getattr(driver, "in_transaction", False):
        connection.exec_driver_sql("BEGIN IMMEDIATE")
    fields = {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(actant_sandboxes)")}
    if fields:
        for name in ("owner_id", "lease_id", "transition"):
            if name not in fields:
                connection.exec_driver_sql(f"ALTER TABLE actant_sandboxes ADD COLUMN {name} TEXT")
    for table in ("actant_messages", "actant_runs"):
        columns = {row[1] for row in connection.exec_driver_sql(f"PRAGMA table_info({table})")}
        if not columns:
            continue
        if "position" not in columns:
            connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN position BIGINT")
        connection.exec_driver_sql(
            f"CREATE UNIQUE INDEX IF NOT EXISTS ux_{table}_position "
            f"ON {table} (agent_id, thread_id, position)"
        )


class ActantThreadModel(ActantRuntimeBase):
    __tablename__ = "actant_threads"

    agent_id: Mapped[str] = mapped_column(Text, primary_key=True)
    thread_id: Mapped[str] = mapped_column(Text, primary_key=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    active_run_id: Mapped[str | None] = mapped_column(Text)
    parent_thread_id: Mapped[str | None] = mapped_column(Text)
    parent_turn_id: Mapped[str | None] = mapped_column(Text)
    parent_tool_call_id: Mapped[str | None] = mapped_column(Text)
    sandbox_id: Mapped[str | None] = mapped_column(Text)
    #: ``AgentThread.sandbox_access``, field by field; all NULL: the definition's.
    sandbox_user: Mapped[str | None] = mapped_column(Text)
    sandbox_writable: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    sandbox_scratch: Mapped[bool | None] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ActantRunModel(ActantRuntimeBase):
    __tablename__ = "actant_runs"
    __table_args__ = (
        Index("ux_actant_runs_position", "agent_id", "thread_id", "position", unique=True),
    )

    position: Mapped[int | None] = mapped_column(BigInteger)

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_turns: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("25"))
    stop_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ActantMessageModel(ActantRuntimeBase):
    """Header for one logical message; its body lives in ordered parts."""

    __tablename__ = "actant_messages"

    message_id: Mapped[str] = mapped_column(Text, primary_key=True)
    # Legacy rows keep their original chronological order before the first positioned row.
    position: Mapped[int | None] = mapped_column(BigInteger)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False)
    turn_id: Mapped[str | None] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    # Provider-reported usage for assistant messages. NULL means the
    # provider did not report it; billing must treat that as unknown,
    # not as free.
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    # The part of input_tokens served from, or written to, the prompt cache.
    cache_read_tokens: Mapped[int | None] = mapped_column(Integer)
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer)
    # ``compaction`` rows mark where the model's view starts; see list_for_model.
    kind: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'message'"))
    tag: Mapped[str | None] = mapped_column(Text)
    # A transaction may insert an answer and a reminder. PostgreSQL's now()
    # would give both the same time and leave their order to random UUIDs.
    # An adapter that supplies timestamps before insertion keeps its own order.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=func.clock_timestamp(),
        server_default=func.now(),
    )
    parts: Mapped[list["ActantMessagePartModel"]] = relationship(
        "ActantMessagePartModel",
        cascade="all, delete-orphan",
        order_by="ActantMessagePartModel.part_index",
        lazy="selectin",
    )

    __table_args__ = (
        Index("ux_actant_messages_position", "agent_id", "thread_id", "position", unique=True),
        Index(
            "ix_actant_messages_thread_kind",
            "agent_id",
            "thread_id",
            "kind",
            "created_at",
            "message_id",
        ),
    )


class ActantMessagePartModel(ActantRuntimeBase):
    """One structured text, thinking, tool-call, or tool-result message part."""

    __tablename__ = "actant_message_parts"

    message_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("actant_messages.message_id", ondelete="CASCADE"),
        primary_key=True,
    )
    part_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str | None] = mapped_column(Text)
    content_blocks: Mapped[list[Block] | None] = mapped_column(BlocksJSONB)
    signature: Mapped[str | None] = mapped_column(Text)
    reasoning_items: Mapped[list[object] | None] = mapped_column(JSONB)
    tool_call_id: Mapped[str | None] = mapped_column(Text)
    tool_name: Mapped[str | None] = mapped_column(Text)
    args: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    result: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    wait_status: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_actant_message_parts_tool_call_id", "tool_call_id"),)


class ActantToolCallModel(ActantRuntimeBase):
    __tablename__ = "actant_tool_calls"

    tool_call_id: Mapped[str] = mapped_column(Text, primary_key=True)
    group_id: Mapped[str] = mapped_column(Text, nullable=False)
    run_id: Mapped[str] = mapped_column(Text, nullable=False)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False)
    turn_id: Mapped[str] = mapped_column(Text, nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    args: Mapped[dict[str, object]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    prompt: Mapped[str | None] = mapped_column(Text)
    wait_request: Mapped[dict[str, object] | None] = mapped_column(JSONB)
    result: Mapped[object | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


#: The whole schema actant's migrations own: the runtime's tables and the sandbox layer's
#: (:data:`~actant.infra.sandbox.postgres.SANDBOX_METADATA`), which declares its own.
ACTANT_RUNTIME_METADATA = MetaData()
for _metadata in (ActantRuntimeBase.metadata, SANDBOX_METADATA):
    for _table in _metadata.sorted_tables:
        _table.to_metadata(ACTANT_RUNTIME_METADATA)


__all__ = [
    "ACTANT_RUNTIME_METADATA",
    "ActantMessageModel",
    "ActantMessagePartModel",
    "ActantReceiptModel",
    "ActantRunModel",
    "ActantRuntimeBase",
    "ActantThreadModel",
    "ActantToolCallModel",
    "create_schema",
]
