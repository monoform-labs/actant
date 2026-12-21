"""SQLAlchemy implementations of Actant's projection-store protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import cast

from sqlalchemy import ColumnElement, and_, func, literal, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, CursorResult
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from actant.infra.blocks import Block, CompactionBlock
from actant.core import JSONObject, new_id
from actant.llm.messages import Message
from actant.runtime.compaction import compaction_of
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.session import message_to_parts, tool_result_content
from actant.runtime.stores.postgres.conversion import (
    message_from_header,
    message_part_row,
    run_from_row,
    set_thread_access,
    thread_from_row,
    tool_call_from_row,
    tool_result_part_row,
)
from actant.runtime.stores.postgres.models import (
    ActantMessageModel,
    ActantMessagePartModel,
    ActantReceiptModel,
    ActantRunModel,
    ActantThreadModel,
    ActantToolCallModel,
)
from actant.runtime.types.session import PartKind
from actant.infra.sandbox.postgres import SQLAlchemySandboxStore
from actant.runtime.types.threads import (
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
    ThreadStatus,
)
from actant.tools.calls import ToolCallRecord, ToolCallStatus


class SQLAlchemyThreadStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def get_or_create(self, agent_id: str, thread_id: str) -> AgentThread:
        async with self.session_factory() as session:
            async with session.begin():
                thread = await _get_or_create_thread(session, agent_id, thread_id)
                return thread_from_row(thread)

    async def get(self, agent_id: str, thread_id: str) -> AgentThread:
        async with self.session_factory() as session:
            thread = await _get_thread(session, agent_id, thread_id)
            if thread is None:
                raise KeyError(thread_id)
            return thread_from_row(thread)

    async def update(self, thread: AgentThread) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                model = await _get_or_create_thread(session, thread.agent_id, thread.id)
                model.status = thread.status.value
                model.turn_count = thread.turn_count
                model.active_run_id = thread.active_run_id
                model.parent_thread_id = thread.parent_thread_id
                model.parent_turn_id = thread.parent_turn_id
                model.parent_tool_call_id = thread.parent_tool_call_id
                model.sandbox_id = thread.sandbox_id
                set_thread_access(model, thread.sandbox_access)
                model.updated_at = datetime.now(UTC)

    async def list_children(self, thread_id: str) -> list[AgentThread]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(ActantThreadModel).where(ActantThreadModel.parent_thread_id == thread_id)
            )
            return [thread_from_row(row) for row in rows]

    async def list_named(self, thread_id: str) -> list[AgentThread]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(ActantThreadModel).where(ActantThreadModel.thread_id == thread_id)
            )
            return [thread_from_row(row) for row in rows]

    async def list_for_agent(self, agent_id: str) -> list[AgentThread]:
        async with self.session_factory() as session:
            rows = await session.execute(
                select(ActantThreadModel)
                .where(ActantThreadModel.agent_id == agent_id)
                .order_by(ActantThreadModel.updated_at.desc())
            )
            return [thread_from_row(row) for row in rows.scalars().all()]


class SQLAlchemyRunStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def create(
        self, agent_id: str, thread_id: str, *, run_id: str, max_turns: int
    ) -> AgentRun:
        run = AgentRun(id=run_id, agent_id=agent_id, thread_id=thread_id, max_turns=max_turns)
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_thread(session, agent_id, thread_id)
                await session.execute(
                    insert(ActantRunModel)
                    .values(
                        # Keep the operator-facing timeline in acquisition order.
                        # PostgreSQL now() predates a wait for the owner lock.
                        created_at=datetime.now(UTC)
                        if session.get_bind().dialect.name == "sqlite"
                        else func.clock_timestamp(),
                        run_id=run.id,
                        agent_id=run.agent_id,
                        thread_id=run.thread_id,
                        status=run.status.value,
                        turn_count=run.turn_count,
                        max_turns=run.max_turns,
                    )
                    .on_conflict_do_nothing(index_elements=[ActantRunModel.run_id])
                )
        return await self.get(run_id)

    async def get(self, run_id: str) -> AgentRun:
        async with self.session_factory() as session:
            run = await session.get(ActantRunModel, run_id)
            if run is None:
                raise KeyError(run_id)
            return run_from_row(run)

    async def latest_id(self, agent_id: str, thread_id: str) -> str | None:
        async with self.session_factory() as session:
            return await session.scalar(
                select(ActantRunModel.run_id)
                .where(ActantRunModel.agent_id == agent_id, ActantRunModel.thread_id == thread_id)
                .order_by(ActantRunModel.created_at.desc())
                .limit(1)
            )

    async def update(self, run: AgentRun) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                model = await session.get(ActantRunModel, run.id)
                if model is None:
                    raise KeyError(run.id)
                model.status = run.status.value
                model.turn_count = run.turn_count
                model.max_turns = run.max_turns
                model.stop_reason = run.stop_reason
                model.updated_at = datetime.now(UTC)

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        async with self.session_factory() as session:
            rows = await session.execute(
                select(ActantRunModel)
                .where(
                    ActantRunModel.agent_id == agent_id,
                    ActantRunModel.thread_id == thread_id,
                )
                .order_by(ActantRunModel.created_at.desc())
            )
            return [run_from_row(row) for row in rows.scalars()]

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> None:
        # Idempotent: missing run = nothing to finalize. Temporal can
        # redeliver ``finalize_run`` after the row has been cleaned up
        # (test teardown, manual cleanup, retention policy); raising
        # KeyError would push the activity into endless retries.
        async with self.session_factory() as session:
            async with session.begin():
                model = await session.get(ActantRunModel, run_id)
                if model is None:
                    return
                model.status = status.value
                model.stop_reason = stop_reason
                model.updated_at = datetime.now(UTC)


async def _next_position(session: AsyncSession, agent_id: str, thread_id: str) -> int:
    """Advance the transcript cursor with its append, even after history retention."""
    model = ActantReceiptModel
    create = insert(model).values(
        agent_id=agent_id,
        thread_id=thread_id,
        kind="sequence",
        key="messages",
        position=1,
        state="",
        data={},
        scope="",
    )
    statement = create.on_conflict_do_update(
        index_elements=["agent_id", "thread_id", "kind", "key"],
        set_={"position": model.position + 1},
    )
    return (await session.execute(statement.returning(model.position))).scalar_one()


def _message_order():
    m = ActantMessageModel
    return m.position.asc().nulls_first(), m.created_at, m.message_id


async def _visible_context(
    session: AsyncSession, agent_id: str, thread_id: str, *, compact: bool
) -> ColumnElement[bool]:
    m = ActantMessageModel
    thread = and_(m.agent_id == agent_id, m.thread_id == thread_id)
    if not compact:
        return and_(thread, m.kind == "message")
    latest = await session.scalar(
        select(m)
        .options(selectinload(m.parts))
        .where(thread, m.kind == "compaction")
        .order_by(m.position.desc().nulls_last(), m.created_at.desc(), m.message_id.desc())
        .limit(1)
    )
    if latest is None:
        return thread
    block = compaction_of(message_from_header(latest))
    kept = block.kept if block is not None else []
    from_latest = (
        m.position >= latest.position
        if latest.position is not None
        else or_(
            m.position.is_not(None),
            tuple_(m.created_at, m.message_id)
            >= tuple_(literal(latest.created_at), literal(latest.message_id)),
        )
    )
    return and_(thread, or_(from_latest, m.message_id.in_(kept)))


class SQLAlchemyMessageStore:
    """Parts-based message persistence.

    Each ``append_*`` call writes one ``ActantMessageModel`` header
    plus N ``ActantMessagePartModel`` rows, decomposed via
    :func:`message_to_parts`. ``list_for_thread`` reads the headers
    with their parts eagerly loaded and assembles ``Message`` objects
    via :func:`parts_to_messages`. Multimodal content (text + asset
    blocks) round-trips through the part rows' ``content_blocks``
    JSONB column.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def append_user(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        tag: str | None = None,
        turn_id: str | None = None,
    ) -> MessageRecord:
        user = Message(
            role="user", content=list(content) if isinstance(content, list) else content, tag=tag
        )
        return await self._append(agent_id, thread_id, turn_id, user)

    async def append_compaction(
        self, agent_id: str, thread_id: str, block: CompactionBlock
    ) -> MessageRecord:
        row = Message(role="user", content=[block], kind="compaction")
        return await self._append(agent_id, thread_id, None, row)

    async def append_assistant(
        self, agent_id: str, thread_id: str, turn_id: str, message: Message
    ) -> MessageRecord:
        return await self._append(agent_id, thread_id, turn_id, message)

    async def append_assistant_with_tool_calls(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        message: Message,
        tool_calls: Sequence[ToolCallRecord],
    ) -> MessageRecord:
        return await self._append(agent_id, thread_id, turn_id, message, tool_calls)

    async def append_tool_result(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        tool_call_id: str,
        name: str,
        result: object,
    ) -> MessageRecord:
        # The lookup and insert share the same lock as cancellation repair.
        async with self.session_factory.begin() as session:
            await _lock_thread(session, agent_id, thread_id)
            existing = await session.scalar(
                select(ActantMessageModel)
                .join(ActantMessageModel.parts)
                .where(
                    ActantMessageModel.agent_id == agent_id,
                    ActantMessageModel.thread_id == thread_id,
                    ActantMessageModel.role == "tool",
                    ActantMessagePartModel.kind == PartKind.TOOL_RESULT.value,
                    ActantMessagePartModel.tool_call_id == tool_call_id,
                )
                .limit(1)
            )
            if existing is not None:
                return MessageRecord(
                    existing.message_id, agent_id, thread_id, message_from_header(existing)
                )

            message_id = new_id("msg")
            session.add(
                ActantMessageModel(
                    message_id=message_id,
                    agent_id=agent_id,
                    thread_id=thread_id,
                    turn_id=turn_id,
                    role="tool",
                    position=await _next_position(session, agent_id, thread_id),
                    tag=f"tool:{name}",
                )
            )
            session.add(tool_result_part_row(message_id, tool_call_id, name, result))
        return MessageRecord(
            message_id,
            agent_id,
            thread_id,
            Message(
                role="tool",
                content=tool_result_content(result),
                tool_call_id=tool_call_id,
                name=name,
            ),
        )

    async def tool_result_ids(self, agent_id: str, thread_id: str) -> set[str]:
        async with self.session_factory() as session:
            ids = await session.scalars(
                select(ActantMessagePartModel.tool_call_id)
                .join(ActantMessageModel)
                .where(
                    ActantMessageModel.agent_id == agent_id,
                    ActantMessageModel.thread_id == thread_id,
                    ActantMessageModel.role == "tool",
                    ActantMessagePartModel.kind == PartKind.TOOL_RESULT.value,
                )
            )
            return {call_id for call_id in ids if call_id is not None}

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[Message]:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(ActantMessageModel)
                    .options(selectinload(ActantMessageModel.parts))
                    .where(
                        ActantMessageModel.agent_id == agent_id,
                        ActantMessageModel.thread_id == thread_id,
                    )
                    .order_by(*_message_order())
                )
            ).all()
            return [message_from_header(row) for row in rows]

    async def list_for_turn(self, agent_id: str, thread_id: str, turn_id: str) -> list[Message]:
        M = ActantMessageModel
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(M)
                    .options(selectinload(M.parts))
                    .where(M.agent_id == agent_id, M.thread_id == thread_id, M.turn_id == turn_id)
                    .order_by(*_message_order())
                )
            ).all()
            return [message_from_header(row) for row in rows]

    async def list_for_model(self, agent_id: str, thread_id: str) -> list[Message]:
        model = ActantMessageModel
        async with self.session_factory() as session:
            visible = await _visible_context(session, agent_id, thread_id, compact=True)
            rows = await session.scalars(
                select(model)
                .options(selectinload(model.parts))
                .where(visible)
                .order_by(*_message_order())
            )
            return [message_from_header(row) for row in rows]

    async def context_ids(self, agent_id: str, thread_id: str, *, compact: bool) -> list[str]:
        async with self.session_factory() as session:
            visible = await _visible_context(session, agent_id, thread_id, compact=compact)
            return list(
                await session.scalars(
                    select(ActantMessageModel.message_id)
                    .where(visible)
                    .order_by(*_message_order())
                )
            )

    async def _append(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str | None,
        message: Message,
        tool_calls: Sequence[ToolCallRecord] = (),
    ) -> MessageRecord:
        message_id = new_id("msg")
        parts = message_to_parts(message)
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_thread(session, agent_id, thread_id)
                session.add(
                    ActantMessageModel(
                        message_id=message_id,
                        agent_id=agent_id,
                        thread_id=thread_id,
                        turn_id=turn_id,
                        role=message.role,
                        position=await _next_position(session, agent_id, thread_id),
                        input_tokens=message.input_tokens,
                        output_tokens=message.output_tokens,
                        cache_read_tokens=message.cache_read_tokens,
                        cache_write_tokens=message.cache_write_tokens,
                        kind=message.kind,
                        tag=message.tag,
                    )
                )
                for index, part in enumerate(parts):
                    session.add(message_part_row(message_id, index, part))
                for tc in tool_calls:
                    session.add(
                        ActantToolCallModel(
                            tool_call_id=tc.id,
                            group_id=tc.group_id,
                            run_id=tc.run_id,
                            agent_id=tc.agent_id,
                            thread_id=tc.thread_id,
                            turn_id=tc.turn_id,
                            turn_index=tc.turn_index,
                            name=tc.name,
                            args=tc.args,
                            status=tc.status.value,
                            prompt=tc.prompt,
                            wait_request=tc.wait_request,
                            result=tc.result,
                        )
                    )
        return MessageRecord(message_id, agent_id, thread_id, message)


class SQLAlchemyToolCallStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def save(self, tc: ToolCallRecord) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                session.add(
                    ActantToolCallModel(
                        tool_call_id=tc.id,
                        group_id=tc.group_id,
                        run_id=tc.run_id,
                        agent_id=tc.agent_id,
                        thread_id=tc.thread_id,
                        turn_id=tc.turn_id,
                        turn_index=tc.turn_index,
                        name=tc.name,
                        args=tc.args,
                        status=tc.status.value,
                        prompt=tc.prompt,
                        wait_request=tc.wait_request,
                        result=tc.result,
                    )
                )

    async def update_status(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object = None,
        prompt: str | None = None,
        wait_request: JSONObject | None = None,
    ) -> bool:
        values: dict[str, object] = {"status": status.value, "updated_at": datetime.now(UTC)}
        if result is not None:
            values["result"] = result
        if prompt is not None:
            values["prompt"] = prompt
        if wait_request is not None:
            values["wait_request"] = wait_request
        async with self.session_factory() as session:
            async with session.begin():
                outcome = await session.execute(
                    update(ActantToolCallModel)
                    .where(
                        ActantToolCallModel.tool_call_id == tc_id,
                        ActantToolCallModel.status.not_in(
                            [
                                status.value
                                for status in (
                                    ToolCallStatus.COMPLETED,
                                    ToolCallStatus.BLOCKED,
                                    ToolCallStatus.FAILED,
                                )
                            ]
                        ),
                    )
                    .values(**values)
                )
                if cast(CursorResult[object], outcome).rowcount == 1:
                    return True
                if await session.get(ActantToolCallModel, tc_id) is None:
                    raise KeyError(tc_id)
                return False

    async def finish_waiting(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object,
    ) -> bool:
        async with self.session_factory() as session:
            async with session.begin():
                outcome = await session.execute(
                    update(ActantToolCallModel)
                    .where(
                        ActantToolCallModel.tool_call_id == tc_id,
                        ActantToolCallModel.status == ToolCallStatus.WAITING.value,
                    )
                    .values(
                        status=status.value,
                        result=result,
                        updated_at=datetime.now(UTC),
                    )
                )
                return cast(CursorResult[object], outcome).rowcount == 1

    async def get(self, tc_id: str) -> ToolCallRecord:
        async with self.session_factory() as session:
            tc = await session.get(ActantToolCallModel, tc_id)
            if tc is None:
                raise KeyError(tc_id)
            return tool_call_from_row(tc)

    async def get_group(self, group_id: str) -> list[ToolCallRecord]:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(ActantToolCallModel)
                    .where(ActantToolCallModel.group_id == group_id)
                    .order_by(ActantToolCallModel.tool_call_id)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]

    async def get_by_run(self, run_id: str) -> list[ToolCallRecord]:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(ActantToolCallModel)
                    .where(ActantToolCallModel.run_id == run_id)
                    .order_by(ActantToolCallModel.created_at)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]

    async def get_open_for_thread(self, agent_id: str, thread_id: str) -> list[ToolCallRecord]:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(ActantToolCallModel)
                    .where(
                        ActantToolCallModel.agent_id == agent_id,
                        ActantToolCallModel.thread_id == thread_id,
                        ActantToolCallModel.status.in_(
                            [
                                ToolCallStatus.REQUESTED.value,
                                ToolCallStatus.RUNNING.value,
                                ToolCallStatus.WAITING.value,
                            ]
                        ),
                    )
                    .order_by(ActantToolCallModel.created_at)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]


class _Receipts:
    def __init__(self, session: AsyncSession, agent_id: str, thread_id: str) -> None:
        self.session = session
        self.agent_id = agent_id
        self.thread_id = thread_id

    def _check(self) -> None:
        if not self.session.in_transaction():
            raise RuntimeError("Receipt access requires the original transaction")

    async def get(self, kind: str, key: str) -> Receipt | None:
        self._check()
        row = await self.session.get(
            ActantReceiptModel, (self.agent_id, self.thread_id, kind, key), populate_existing=True
        )
        return _read_receipt(row) if row is not None else None

    async def put(self, receipt: Receipt) -> None:
        self._check()
        fields = dict(
            position=receipt.position,
            state=receipt.state,
            data=receipt.data,
            scope=receipt.scope,
            ready_at=receipt.ready_at,
        )
        statement = insert(ActantReceiptModel).values(
            agent_id=self.agent_id,
            thread_id=self.thread_id,
            kind=receipt.kind,
            key=receipt.key,
            **fields,
        )
        await self.session.execute(
            statement.on_conflict_do_update(
                index_elements=["agent_id", "thread_id", "kind", "key"], set_=fields
            )
        )

    async def ordered(self, kind: str, *, state: str | None = None) -> list[Receipt]:
        self._check()
        m = ActantReceiptModel
        statement = select(m).where(
            m.agent_id == self.agent_id, m.thread_id == self.thread_id, m.kind == kind
        )
        if state is not None:
            statement = statement.where(m.state == state)
        rows = await self.session.scalars(
            statement.order_by(m.position, m.key).execution_options(populate_existing=True)
        )
        return [_read_receipt(row) for row in rows]


def _read_receipt(row: ActantReceiptModel) -> Receipt:
    return Receipt(row.kind, row.key, row.data, row.state, row.position, row.scope, row.ready_at)


class SQLAlchemyRuntimeStores:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.sandboxes = SQLAlchemySandboxStore(session_factory)
        self.threads = SQLAlchemyThreadStore(session_factory)
        self.runs = SQLAlchemyRunStore(session_factory)
        self.messages = SQLAlchemyMessageStore(session_factory)
        self.tool_calls = SQLAlchemyToolCallStore(session_factory)

    async def due_receipts(self, kind: str, scope: str, *, before: float, limit: int) -> list[Due]:
        m = ActantReceiptModel
        async with self.threads.session_factory() as session:
            rows = await session.execute(
                select(m.agent_id, m.thread_id, m.key)
                .where(m.kind == kind, m.scope == scope, m.ready_at <= before)
                .order_by(m.ready_at, m.agent_id, m.thread_id, m.key)
                .limit(max(limit, 0))
            )
            return [Due(a, t, key) for a, t, key in rows]

    @asynccontextmanager
    async def thread_transaction(
        self, agent_id: str, thread_id: str
    ) -> AsyncIterator[LockedThread]:
        key = (agent_id, thread_id)
        async with self.thread_transactions([key]) as locked:
            yield locked[key]

    @asynccontextmanager
    async def thread_transactions(
        self, identities: Sequence[tuple[str, str]]
    ) -> AsyncIterator[dict[tuple[str, str], LockedThread]]:
        async with self.threads.session_factory.begin() as session:
            group = object()
            locked = {}
            for agent_id, thread_id in sorted(set(identities)):
                await _lock_thread(session, agent_id, thread_id)
                # Each view authorizes its own writes. Only the outer session commits.
                tx = SQLAlchemyRuntimeStores(
                    async_sessionmaker(
                        await session.connection(),
                        expire_on_commit=False,
                        join_transaction_mode="rollback_only",
                        info={"actant_locked_thread": (agent_id, thread_id)},
                    )
                )
                locked[agent_id, thread_id] = LockedThread(
                    agent_id,
                    thread_id,
                    tx.threads,
                    tx.runs,
                    tx.messages,
                    tx.tool_calls,
                    _Receipts(session, agent_id, thread_id),
                    group,
                )
            yield locked


def _require_transaction(connection: Connection) -> None:
    # Server isolation describes a single statement even when the driver
    # commits each statement. Inspect the checked-out connection, including
    # caller-supplied binds and engine defaults, before the first write.
    driver = connection.connection.dbapi_connection
    if connection.dialect.name == "sqlite":
        autocommit = getattr(driver, "isolation_level", None) is None
    else:
        autocommit = getattr(driver, "autocommit", None) is not False
    if autocommit:
        raise ValueError(
            "Actant projection writes require a transactional driver without AUTOCOMMIT"
        )


async def _lock_thread(session: AsyncSession, agent_id: str, thread_id: str) -> None:
    """Serialize appends with the snapshot a compaction or turn is about to publish."""
    locked = session.info.get("actant_locked_thread")
    if locked is not None:
        if locked != (agent_id, thread_id):
            raise ValueError("cannot write another thread inside a thread transaction")
        return
    await (await session.connection()).run_sync(_require_transaction)
    create = (
        insert(ActantThreadModel)
        .values(agent_id=agent_id, thread_id=thread_id, status=ThreadStatus.IDLE.value)
        .on_conflict_do_nothing()
    )
    if session.get_bind().dialect.name == "sqlite":
        # SQLite ignores FOR UPDATE. Start the write before assigning message timestamps.
        await session.execute(create)
        return
    # A repeatable snapshot taken before waiting for this lock would still miss
    # the other writer's message. Check the actual transaction, including outer binds.
    lock = (
        select(func.current_setting("transaction_isolation"))
        .select_from(ActantThreadModel)
        .where(ActantThreadModel.agent_id == agent_id, ActantThreadModel.thread_id == thread_id)
        .with_for_update()
    )
    isolation = await session.scalar(lock)
    if isolation is None:
        await session.execute(create)
        isolation = await session.scalar(lock)
    if isolation != "read committed":
        raise ValueError("Actant projection writes require PostgreSQL READ COMMITTED")


async def _get_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel | None:
    return await session.get(
        ActantThreadModel,
        {"agent_id": agent_id, "thread_id": thread_id},
    )


async def _get_or_create_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel:
    thread = await _get_thread(session, agent_id, thread_id)
    if thread is not None:
        return thread
    await _lock_thread(session, agent_id, thread_id)
    thread = await _get_thread(session, agent_id, thread_id)
    assert thread is not None
    return thread


__all__ = [
    "SQLAlchemyMessageStore",
    "SQLAlchemyRunStore",
    "SQLAlchemyRuntimeStores",
    "SQLAlchemyThreadStore",
    "SQLAlchemyToolCallStore",
]
