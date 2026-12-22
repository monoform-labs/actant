"""The rows a thread is made of: what was said, asked, answered, and is still owed.

They are the record. Temporal decides when each step runs, and reads them to know what is left.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, TypeVar, cast

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Dialect,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Sequence,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from actant.infra.blocks import BLOCKS, Block
from actant.core import JSONValue
from actant.infra.sandbox.postgres import SANDBOX_METADATA
from actant.runtime.types.session import PartKind, WaitStatus
from actant.runtime.types.threads import RunStatus, ThreadStatus
from actant.tools.calls import ToolCallStatus


class ActantRuntimeBase(DeclarativeBase):
    pass


_Name = TypeVar("_Name", bound=StrEnum)
MESSAGE_POSITION = Sequence("actant_message_position")
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def storable(value: Any) -> Any:
    """``value`` as Postgres can hold it. A tool's output may be any bytes read as text: a NUL
    or half a surrogate pair becomes U+FFFD, and a number that is not finite its name."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("\ufffd", value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {storable(name): storable(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [storable(item) for item in value]
    return value


class StoredText(TypeDecorator[str]):
    """Text someone else wrote, made :func:`storable`."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: str | None, dialect: Dialect) -> str | None:
        return cast(str | None, storable(value))


class StoredEnum(TypeDecorator[_Name]):
    """A name from ``enum``, checked on every write and read."""

    impl = Text
    cache_ok = True

    def __init__(self, enum: type[_Name]) -> None:
        super().__init__()
        self.enum = enum

    def process_bind_param(self, value: _Name | None, dialect: Dialect) -> str | None:
        return None if value is None else str(self.enum(value))

    def process_result_value(self, value: str | None, dialect: Dialect) -> _Name | None:
        return None if value is None else self.enum(value)


class StoredJSONB(TypeDecorator[Any]):
    """JSON someone else wrote, made :func:`storable`."""

    impl = JSONB(none_as_null=True)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Dialect) -> Any:
        return storable(value)


class BlocksJSONB(TypeDecorator[list[Block]]):
    """JSONB holding :data:`~actant.infra.blocks.Block` lists, validated on every write and read."""

    impl = JSONB
    cache_ok = True

    def process_bind_param(self, value: list[Block] | None, dialect: Dialect) -> JSONValue:
        return (
            None
            if value is None
            else storable(BLOCKS.dump_python(BLOCKS.validate_python(value), mode="json"))
        )

    def process_result_value(self, value: object, dialect: Dialect) -> list[Block] | None:
        return None if value is None else BLOCKS.validate_python(value)


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(ACTANT_RUNTIME_METADATA.create_all)


class ActantThreadModel(ActantRuntimeBase):
    __tablename__ = "actant_threads"

    agent_id: Mapped[str] = mapped_column(Text, primary_key=True)
    thread_id: Mapped[str] = mapped_column(Text, primary_key=True)
    status: Mapped[ThreadStatus] = mapped_column(StoredEnum(ThreadStatus), nullable=False)
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    active_run_id: Mapped[str | None] = mapped_column(Text)
    task_queue: Mapped[str | None] = mapped_column(Text)
    parent_thread_id: Mapped[str | None] = mapped_column(Text)
    # The run that last sent it work: what that run's cancel stops.
    parent_run_id: Mapped[str | None] = mapped_column(Text)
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
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=lambda: datetime.now(UTC),
    )


class ActantRunModel(ActantRuntimeBase):
    __tablename__ = "actant_runs"

    run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[RunStatus] = mapped_column(StoredEnum(RunStatus), nullable=False)
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_turns: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("25"))
    stop_reason: Mapped[str | None] = mapped_column(StoredText)
    # When its parent had been told and its cancel cleaned up. NULL on a run that has ended:
    # that is still owed.
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=lambda: datetime.now(UTC),
    )

    __table_args__ = (
        Index("ix_actant_runs_unsettled", "updated_at", postgresql_where=settled_at.is_(None)),
        Index(
            "ix_actant_runs_open",
            "agent_id",
            "thread_id",
            unique=True,
            postgresql_where=status == RunStatus.ACTIVE,
        ),
    )


class ActantMessageModel(ActantRuntimeBase):
    """Header for one logical message; its body lives in ordered parts."""

    __tablename__ = "actant_messages"

    message_id: Mapped[str] = mapped_column(Text, primary_key=True)
    # The transcript's order. NULL: sent, and queued until a turn takes it.
    position: Mapped[int | None] = mapped_column(BigInteger, MESSAGE_POSITION)
    # The sender's name for the message: one per thread, so a message sent again is one message.
    key: Mapped[str | None] = mapped_column(Text)
    agent_id: Mapped[str] = mapped_column(Text, nullable=False)
    thread_id: Mapped[str] = mapped_column(Text, nullable=False)
    # The run it was read by, or was opened for: a queued message with none is owed a run.
    run_id: Mapped[str | None] = mapped_column(Text)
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
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    parts: Mapped[list["ActantMessagePartModel"]] = relationship(
        "ActantMessagePartModel",
        cascade="all, delete-orphan",
        order_by="ActantMessagePartModel.part_index",
        lazy="selectin",
    )

    __table_args__ = (
        Index("ix_actant_messages_position", "agent_id", "thread_id", "position", unique=True),
        Index("ix_actant_messages_key", "agent_id", "thread_id", "key", unique=True),
        Index("ix_actant_messages_queued", "created_at", postgresql_where=position.is_(None)),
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
    kind: Mapped[PartKind] = mapped_column(StoredEnum(PartKind), nullable=False)
    content: Mapped[str | None] = mapped_column(StoredText)
    content_blocks: Mapped[list[Block] | None] = mapped_column(BlocksJSONB)
    signature: Mapped[str | None] = mapped_column(StoredText)
    reasoning_items: Mapped[list[object] | None] = mapped_column(StoredJSONB)
    tool_call_id: Mapped[str | None] = mapped_column(Text)
    tool_name: Mapped[str | None] = mapped_column(Text)
    args: Mapped[dict[str, object] | None] = mapped_column(StoredJSONB)
    result: Mapped[dict[str, object] | None] = mapped_column(StoredJSONB)
    wait_status: Mapped[WaitStatus | None] = mapped_column(StoredEnum(WaitStatus))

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
        StoredJSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    status: Mapped[ToolCallStatus] = mapped_column(StoredEnum(ToolCallStatus), nullable=False)
    prompt: Mapped[str | None] = mapped_column(StoredText)
    wait_request: Mapped[dict[str, object] | None] = mapped_column(StoredJSONB)
    # The person's answer to a waiting call, stored before its workflow is told of it.
    resolution: Mapped[dict[str, object] | None] = mapped_column(StoredJSONB)
    result: Mapped[object | None] = mapped_column(StoredJSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=lambda: datetime.now(UTC),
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
    "ActantRunModel",
    "ActantRuntimeBase",
    "ActantThreadModel",
    "ActantToolCallModel",
    "create_schema",
]
