"""SQLAlchemy implementations of Actant's projection-store protocols."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from itertools import groupby
from typing import Any, cast

from sqlalchemy import ColumnElement, Select, exists, func, null, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import InstrumentedAttribute, aliased, selectinload

from actant.infra.blocks import Block, CompactionBlock
from actant.core import JSONObject, new_id
from actant.llm.messages import Message
from actant.runtime.compaction import compaction_of
from actant.runtime.exceptions import MessageConflict
from actant.runtime.session import message_to_parts
from actant.runtime.stores.postgres.conversion import (
    message_from_header,
    message_part_row,
    run_from_row,
    set_thread_access,
    thread_from_row,
    tool_call_from_row,
    tool_call_row,
    tool_result_part_row,
)
from actant.runtime.stores.postgres.models import (
    ActantMessageModel,
    ActantMessagePartModel,
    ActantRunModel,
    ActantThreadModel,
    MESSAGE_POSITION,
    ActantToolCallModel,
)
from actant.runtime.interfaces.stores import RunClosedError
from actant.runtime.types.session import PartKind
from actant.infra.sandbox.postgres import SQLAlchemySandboxStore
from actant.runtime.types.threads import (
    ABANDONED,
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
    StoredTurn,
    ThreadActivity,
    ThreadLinks,
    ThreadStatus,
)
from actant.tools.calls import TERMINAL, ToolCallRecord, ToolCallStatus

#: The result an open tool call of a cancelled run is closed with: it ran to no completion.
CANCELLED_RESULT = {"status": "cancelled", "reason": "session_cancelled"}

_THREAD_STATUS = {
    RunStatus.FAILED: ThreadStatus.FAILED,
    RunStatus.CANCELLED: ThreadStatus.CANCELLED,
}


class SQLAlchemyThreadStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def get_or_create(
        self, agent_id: str, thread_id: str, links: ThreadLinks | None = None
    ) -> AgentThread:
        async with self.session_factory() as session:
            async with session.begin():
                thread = await _linked_thread(session, agent_id, thread_id, links)
                return thread_from_row(thread)

    async def unattended(self, task_queue: str, *, older_than_s: float) -> list[AgentThread]:
        T, M, R, C = ActantThreadModel, ActantMessageModel, ActantRunModel, ActantToolCallModel
        before = func.now() - timedelta(seconds=older_than_s)
        unread = exists().where(
            M.agent_id == T.agent_id,
            M.thread_id == T.thread_id,
            M.position.is_(None),
            M.run_id.is_(None),
            M.created_at <= before,
        )
        unsettled = exists().where(
            R.agent_id == T.agent_id,
            R.thread_id == T.thread_id,
            R.settled_at.is_(None),
            R.updated_at <= before,
        )
        answered = exists().where(  # however long the person took
            C.agent_id == T.agent_id,
            C.thread_id == T.thread_id,
            C.status == ToolCallStatus.WAITING,
            C.resolution.is_not(None),
        )
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(T).where(T.task_queue == task_queue, or_(unread, unsettled, answered))
            )
            return [thread_from_row(row) for row in rows]

    async def cancel(
        self, agent_id: str, thread_id: str, *, run_id: str | None = None
    ) -> str | None:
        R = ActantRunModel
        async with self.session_factory() as session:
            async with session.begin():
                thread = await _lock_thread(session, agent_id, thread_id)
                if thread is None:
                    raise KeyError(thread_id)
                if run_id is None or thread.active_run_id == run_id:
                    await _end_open_run(session, thread, RunStatus.CANCELLED, None)
                pending = select(R.run_id).where(
                    R.agent_id == agent_id,
                    R.thread_id == thread_id,
                    R.status == RunStatus.CANCELLED,
                    R.settled_at.is_(None),
                )
                if run_id is not None:
                    return await session.scalar(pending.where(R.run_id == run_id))
                thread.status = ThreadStatus.CANCELLED
                for message_id in await session.scalars(_queued(agent_id, thread_id)):
                    await _take(session, message_id)
                return await session.scalar(pending.order_by(R.created_at.desc()).limit(1))

    async def get(self, agent_id: str, thread_id: str) -> AgentThread:
        async with self.session_factory() as session:
            thread = await _get_thread(session, agent_id, thread_id)
            if thread is None:
                raise KeyError(thread_id)
            return thread_from_row(thread)

    async def activity(self, keys: Sequence[tuple[str, str]]) -> list[ThreadActivity]:
        if not keys:
            return []
        by_thread: dict[tuple[str, str], ThreadActivity] = {}
        async with self.session_factory() as session:
            rows = await session.execute(_activity(keys))
            for (actor, last), group in groupby(rows, key=lambda row: (row[0], row[1])):
                messages = [m for _, _, m in group if m is not None]
                by_thread[actor.agent_id, actor.thread_id] = ThreadActivity(
                    thread_from_row(actor),
                    run_from_row(last) if last else None,
                    [message_from_header(m) for m in messages],
                    any(m.position is None for m in messages),
                )
        return [by_thread[key] for key in keys if key in by_thread]

    async def list_children(self, thread_id: str, run_id: str | None = None) -> list[AgentThread]:
        T = ActantThreadModel
        children = select(T).where(T.parent_thread_id == thread_id)
        if run_id is not None:
            children = children.where(T.parent_run_id == run_id)
        async with self.session_factory() as session:
            rows = await session.scalars(children)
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
        async with self.session_factory() as session:
            async with session.begin():
                return await _open_run(session, agent_id, thread_id, run_id, max_turns)

    async def wanted(self, agent_id: str, thread_id: str, run_id: str) -> bool:
        unread = _queued(agent_id, thread_id).where(ActantMessageModel.run_id.is_(None))
        opened = select(ActantRunModel.run_id).where(ActantRunModel.run_id == run_id)
        async with self.session_factory() as session:
            return bool(await session.scalar(select(or_(unread.exists(), opened.exists()))))

    async def create_for_queued(
        self, agent_id: str, thread_id: str, *, run_id: str, max_turns: int
    ) -> AgentRun | None:
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_thread(session, agent_id, thread_id)
                unread = _queued(agent_id, thread_id).where(ActantMessageModel.run_id.is_(None))
                queued = await session.scalar(unread.limit(1))
                if queued is None and await session.get(ActantRunModel, run_id) is None:
                    return None
                return await _open_run(session, agent_id, thread_id, run_id, max_turns)

    async def get(self, run_id: str) -> AgentRun:
        async with self.session_factory() as session:
            run = await session.get(ActantRunModel, run_id)
            if run is None:
                raise KeyError(run_id)
            return run_from_row(run)

    async def save_turn(
        self,
        run_id: str,
        turn_id: str,
        answer: Message,
        tool_calls: Sequence[ToolCallRecord],
        *,
        reminder: Message | None = None,
    ) -> StoredTurn | None:
        async with self.session_factory() as session:
            async with session.begin():
                thread, run = await _lock_open_run(session, run_id)
                stored = await session.scalar(
                    select(ActantMessageModel.message_id)
                    .where(
                        ActantMessageModel.agent_id == run.agent_id,
                        ActantMessageModel.thread_id == run.thread_id,
                        ActantMessageModel.turn_id == turn_id,
                        ActantMessageModel.role == "assistant",
                    )
                    .limit(1)
                )
                if stored is not None:
                    return None
                turn = await _add_calls(session, answer, tool_calls)
                _add_message(session, run.agent_id, run.thread_id, turn_id, turn.answer)
                if reminder is not None:
                    await session.flush()  # the answer's place comes first
                    row = _add_message(session, run.agent_id, run.thread_id, turn_id, reminder)
                    row.run_id = run_id
                thread.turn_count += 1
                run.turn_count += 1
                return turn

    async def unsettled(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        R = ActantRunModel
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(R)
                .where(R.agent_id == agent_id, R.thread_id == thread_id, R.settled_at.is_(None))
                .order_by(R.created_at)
            )
            return [run_from_row(row) for row in rows]

    async def settle(self, run_id: str) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(ActantRunModel)
                    .where(ActantRunModel.run_id == run_id)
                    .values(settled_at=func.now())
                )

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
    ) -> AgentRun | None:
        async with self.session_factory() as session:
            async with session.begin():
                run = await session.get(ActantRunModel, run_id)
                if run is None:
                    return None
                thread = await _lock_thread(session, run.agent_id, run.thread_id)
                await session.refresh(run)
                if thread is not None and run.status is RunStatus.ACTIVE:
                    await _finish_run(session, thread, run, status, stop_reason)
                return run_from_row(run)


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

    async def enqueue(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        tag: str | None = None,
        key: str | None = None,
        wake_cancelled: bool = True,
        links: ThreadLinks | None = None,
    ) -> bool:
        async with self.session_factory() as session:
            async with session.begin():
                thread = await _linked_thread(session, agent_id, thread_id, links)
                queue = wake_cancelled or thread.status is not ThreadStatus.CANCELLED
                if key is not None:
                    # A user message has one prompt part. Compare through its column type
                    # so a retry gets the same text and block normalization as the write.
                    M, P = ActantMessageModel, ActantMessagePartModel
                    same_input = (
                        P.content == content
                        if isinstance(content, str)
                        else P.content_blocks == content
                    )
                    matches = await session.scalar(
                        select(M.tag.is_not_distinct_from(tag) & M.parts.any(same_input)).where(
                            M.agent_id == agent_id, M.thread_id == thread_id, M.key == key
                        )
                    )
                    if matches is False:
                        raise MessageConflict("Message key already used for another input")
                    if matches:
                        return queue
                message = Message(
                    role="user",
                    content=list(content) if isinstance(content, list) else content,
                    tag=tag,
                )
                row = _add_message(session, agent_id, thread_id, None, message)
                row.key = key
                row.created_at = func.clock_timestamp()  # under the lock: in the order queued
                if queue:
                    row.position = null()
                return queue

    async def queued(self, agent_id: str, thread_id: str) -> list[Message]:
        M = ActantMessageModel
        return await self._list(
            M.agent_id == agent_id,
            M.thread_id == thread_id,
            M.position.is_(None),
            order=(M.created_at, M.message_id),
        )

    async def inbox(self, agent_id: str, thread_id: str) -> list[Message]:
        M = ActantMessageModel
        return await self._list(
            M.agent_id == agent_id,
            M.thread_id == thread_id,
            _incoming(),
            order=(M.position, M.created_at, M.message_id),
        )

    async def take(self, messages: Sequence[Message], *, run_id: str, turn_id: str) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_open_run(session, run_id)
                for message in messages:
                    await _take(session, message.id, run_id=run_id, turn_id=turn_id)

    async def tagged(self, run_id: str, tag: str) -> bool:
        M = ActantMessageModel
        found = select(M.message_id).where(M.run_id == run_id, M.tag == tag)
        async with self.session_factory() as session:
            return bool(await session.scalar(select(found.exists())))

    async def append_compaction(
        self, agent_id: str, thread_id: str, block: CompactionBlock
    ) -> MessageRecord:
        row = Message(role="user", content=[block], kind="compaction")
        return await self._append(agent_id, thread_id, None, row)

    async def append_assistant(
        self, agent_id: str, thread_id: str, turn_id: str, message: Message
    ) -> MessageRecord:
        return await self._append(agent_id, thread_id, turn_id, message)

    async def append_tool_result(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        tool_call_id: str,
        name: str,
        result: object,
    ) -> MessageRecord:
        """The call's one result message: the first stands, and is what is returned."""
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_thread(session, agent_id, thread_id)
                message_id = await _add_tool_result(
                    session, agent_id, thread_id, turn_id, tool_call_id, name, result
                )
        [message] = await self._list(
            ActantMessageModel.message_id == message_id, order=(ActantMessageModel.position,)
        )
        return MessageRecord(message_id, agent_id, thread_id, message)

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[Message]:
        return await self._transcript(agent_id, thread_id)

    async def latest_tagged(
        self, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
    ) -> list[Message]:
        if not tags:
            return []
        M = ActantMessageModel
        boundary = select(M.position).where(M.message_id == through).scalar_subquery()
        latest = (
            select(func.max(M.position))
            .where(M.agent_id == agent_id, M.thread_id == thread_id, M.kind == "message")
            .where(M.tag.in_(tags), M.position <= boundary)
            .group_by(M.tag)
        )
        async with self.session_factory() as session:
            positions = (await session.scalars(latest)).all()
        return await self._transcript(agent_id, thread_id, M.position.in_(positions))

    async def list_for_turn(self, agent_id: str, thread_id: str, turn_id: str) -> list[Message]:
        return await self._transcript(agent_id, thread_id, ActantMessageModel.turn_id == turn_id)

    async def list_for_model(self, agent_id: str, thread_id: str) -> list[Message]:
        M = ActantMessageModel
        async with self.session_factory() as session:
            latest = (
                await session.scalars(
                    select(M)
                    .options(selectinload(M.parts))
                    .where(M.agent_id == agent_id, M.thread_id == thread_id)
                    .where(M.kind == "compaction")
                    .order_by(M.position.desc())
                    .limit(1)
                )
            ).first()
        if latest is None:
            return await self._transcript(agent_id, thread_id)
        block = compaction_of(message_from_header(latest))
        kept = block.kept if block is not None else []
        # Not its own place: a message stored while the summary was being written comes
        # before it, unread by it.
        read = select(M.position).where(M.message_id == (block.seen if block else None))
        after = func.coalesce(read.scalar_subquery(), latest.position)
        kept = [*kept, latest.message_id]
        return await self._transcript(
            agent_id, thread_id, or_(M.position > after, M.message_id.in_(kept))
        )

    async def _transcript(
        self, agent_id: str, thread_id: str, *where: ColumnElement[bool]
    ) -> list[Message]:
        M = ActantMessageModel
        return await self._list(
            M.agent_id == agent_id,
            M.thread_id == thread_id,
            M.position.is_not(None),
            *where,
            order=(M.position,),
        )

    async def _list(
        self, *where: ColumnElement[bool], order: tuple[InstrumentedAttribute[Any], ...]
    ) -> list[Message]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(ActantMessageModel)
                .options(selectinload(ActantMessageModel.parts))
                .where(*where)
                .order_by(*order)
            )
            return [message_from_header(row) for row in rows]

    async def _append(
        self, agent_id: str, thread_id: str, turn_id: str | None, message: Message
    ) -> MessageRecord:
        async with self.session_factory() as session:
            async with session.begin():
                await _lock_thread(session, agent_id, thread_id)
                row = _add_message(session, agent_id, thread_id, turn_id, message)
        return MessageRecord(row.message_id, agent_id, thread_id, message)


class SQLAlchemyToolCallStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def save(self, tc: ToolCallRecord) -> None:
        async with self.session_factory() as session:
            async with session.begin():
                session.add(tool_call_row(tc))

    async def update_status(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object = None,
        prompt: str | None = None,
        wait_request: JSONObject | None = None,
    ) -> bool:
        values: dict[str, object] = {"status": status}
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
                        ActantToolCallModel.status.not_in(TERMINAL),
                    )
                    .values(**values)
                )
                if cast(CursorResult[object], outcome).rowcount == 1:
                    return True
                if await session.get(ActantToolCallModel, tc_id) is None:
                    raise KeyError(tc_id)
                return False

    async def get(self, tc_id: str) -> ToolCallRecord:
        async with self.session_factory() as session:
            tc = await session.get(ActantToolCallModel, tc_id)
            if tc is None:
                raise KeyError(tc_id)
            return tool_call_from_row(tc)

    async def answer(self, tc_id: str, resolution: JSONObject) -> None:
        C = ActantToolCallModel
        async with self.session_factory() as session:
            async with session.begin():
                await session.execute(
                    update(C)
                    .where(C.tool_call_id == tc_id, C.status == ToolCallStatus.WAITING)
                    .where(C.resolution.is_(None))
                    .values(resolution=resolution)
                )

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
                        ActantToolCallModel.status.not_in(TERMINAL),
                    )
                    .order_by(ActantToolCallModel.created_at)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]


class SQLAlchemyRuntimeStores:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.sandboxes = SQLAlchemySandboxStore(session_factory)
        self.threads = SQLAlchemyThreadStore(session_factory)
        self.runs = SQLAlchemyRunStore(session_factory)
        self.messages = SQLAlchemyMessageStore(session_factory)
        self.tool_calls = SQLAlchemyToolCallStore(session_factory)


def _incoming() -> ColumnElement[bool]:
    M = ActantMessageModel
    return ((M.role == "user") & M.tag.is_not(None)) | M.position.is_(None)


def _activity(
    keys: Sequence[tuple[str, str]],
) -> Select[tuple[ActantThreadModel, ActantRunModel, ActantMessageModel]]:
    T, R, M = ActantThreadModel, ActantRunModel, ActantMessageModel
    latest = (
        select(R)
        .where(R.thread_id.in_([thread for _, thread in keys]))
        .distinct(R.agent_id, R.thread_id)
        .order_by(R.agent_id, R.thread_id, R.created_at.desc())
    )
    run = aliased(R, latest.subquery())
    # One snapshot: a message moves from queue to transcript as the run takes it.
    return (
        select(T, run, M)
        .where(tuple_(T.agent_id, T.thread_id).in_(keys))
        .outerjoin_from(T, run, (run.agent_id == T.agent_id) & (run.thread_id == T.thread_id))
        .outerjoin_from(
            T,
            M,
            (M.agent_id == T.agent_id) & (M.thread_id == T.thread_id) & _incoming(),
        )
        .order_by(T.agent_id, T.thread_id, M.position.nulls_last(), M.created_at, M.message_id)
    )


async def _get_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel | None:
    return await session.get(
        ActantThreadModel,
        {"agent_id": agent_id, "thread_id": thread_id},
    )


async def _linked_thread(
    session: AsyncSession, agent_id: str, thread_id: str, links: ThreadLinks | None
) -> ActantThreadModel:
    """The thread's row, held, with ``links`` recorded. A cancel ends the parent's run, then
    stops the children it can see: with that run held open here, this is one of them."""
    links = links or ThreadLinks()
    if links.parent_run_id is not None:
        await _lock_open_run(session, links.parent_run_id)
    thread = await _get_or_create_thread(session, agent_id, thread_id)
    thread.task_queue = links.task_queue or thread.task_queue
    thread.parent_thread_id = thread.parent_thread_id or links.parent_thread_id
    thread.parent_run_id = links.parent_run_id or thread.parent_run_id
    thread.parent_tool_call_id = links.parent_tool_call_id or thread.parent_tool_call_id
    thread.sandbox_id = thread.sandbox_id or links.sandbox_id
    if thread.sandbox_user is None:
        set_thread_access(thread, links.sandbox_access)
    return thread


async def _get_or_create_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel:
    """The thread's row, held until the transaction ends."""
    thread = await _lock_thread(session, agent_id, thread_id)
    if thread is None:
        await session.execute(
            insert(ActantThreadModel)
            .values(agent_id=agent_id, thread_id=thread_id, status=ThreadStatus.IDLE)
            .on_conflict_do_nothing()  # another transaction may be creating it too
        )
        thread = await _lock_thread(session, agent_id, thread_id)
    assert thread is not None
    return thread


async def _lock_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel | None:
    return await session.get(
        ActantThreadModel,
        {"agent_id": agent_id, "thread_id": thread_id},
        with_for_update=True,
        populate_existing=True,
    )


async def _lock_open_run(
    session: AsyncSession, run_id: str
) -> tuple[ActantThreadModel, ActantRunModel]:
    run = await session.get(ActantRunModel, run_id)
    if run is None:
        raise KeyError(run_id)
    thread = await _lock_thread(session, run.agent_id, run.thread_id)
    await session.refresh(run)
    if thread is None or run.status is not RunStatus.ACTIVE:
        raise RunClosedError(f"run {run_id} has ended: {run.status}")
    return thread, run


async def _open_run(
    session: AsyncSession, agent_id: str, thread_id: str, run_id: str, max_turns: int
) -> AgentRun:
    thread = await _get_or_create_thread(session, agent_id, thread_id)
    run = await session.get(ActantRunModel, run_id)
    if run is None:
        await _end_open_run(session, thread, RunStatus.FAILED, ABANDONED)
        opened = AgentRun(id=run_id, agent_id=agent_id, thread_id=thread_id, max_turns=max_turns)
        run = ActantRunModel(
            run_id=run_id,
            agent_id=agent_id,
            thread_id=thread_id,
            status=opened.status,
            turn_count=0,
            max_turns=max_turns,
            created_at=func.clock_timestamp(),  # under the lock: in the order opened
        )
        session.add(run)
        await session.flush()
        await session.refresh(run)
        thread.active_run_id = run_id
        thread.status = ThreadStatus.ACTIVE
        M = ActantMessageModel
        await session.execute(
            update(M)
            .where(M.agent_id == agent_id, M.thread_id == thread_id, M.position.is_(None))
            .values(run_id=run_id)
        )
    return run_from_row(run)


async def _end_open_run(
    session: AsyncSession, thread: ActantThreadModel, status: RunStatus, stop_reason: str | None
) -> None:
    """End the held thread's open run, if it has one."""
    if thread.active_run_id is None:
        return
    run = await session.get(ActantRunModel, thread.active_run_id, populate_existing=True)
    if run is not None and run.status is RunStatus.ACTIVE:
        await _finish_run(session, thread, run, status, stop_reason)
        await session.flush()


async def _finish_run(
    session: AsyncSession,
    thread: ActantThreadModel,
    run: ActantRunModel,
    status: RunStatus,
    stop_reason: str | None,
) -> None:
    """End an open run whose thread is held. A provider refuses a tool call without a
    result, so every call of the run leaves with one. A message it was opened for joins the
    transcript even if no turn got as far as taking it."""
    run.status = status
    run.stop_reason = stop_reason
    calls = await session.scalars(
        select(ActantToolCallModel)
        .where(ActantToolCallModel.run_id == run.run_id)
        .order_by(ActantToolCallModel.turn_index, ActantToolCallModel.tool_call_id)
        .with_for_update()
    )
    for call in calls:
        if ToolCallStatus(call.status) not in TERMINAL:
            cancelled = status is RunStatus.CANCELLED
            call.status = ToolCallStatus.COMPLETED if cancelled else ToolCallStatus.FAILED
            call.result = (
                dict(CANCELLED_RESULT)
                if cancelled
                else {"error": f"run {status}; tool outcome uncertain: {stop_reason or 'unknown'}"}
            )
        await _add_tool_result(
            session,
            call.agent_id,
            call.thread_id,
            call.turn_id,
            call.tool_call_id,
            call.name,
            call.result if call.result is not None else {"error": "No result"},
        )
    opened_for = _queued(run.agent_id, run.thread_id).where(
        ActantMessageModel.run_id == run.run_id
    )
    for message_id in await session.scalars(opened_for):
        await _take(session, message_id, run_id=run.run_id)
    if thread.active_run_id == run.run_id:
        thread.active_run_id = None
        thread.status = _THREAD_STATUS.get(status, ThreadStatus.IDLE)


def _queued(agent_id: str, thread_id: str) -> Select[tuple[str]]:
    M = ActantMessageModel
    return (
        select(M.message_id)
        .where(M.agent_id == agent_id, M.thread_id == thread_id, M.position.is_(None))
        .order_by(M.created_at, M.message_id)
    )


async def _take(
    session: AsyncSession,
    message_id: str | None,
    *,
    run_id: str | None = None,
    turn_id: str | None = None,
) -> None:
    await session.execute(
        update(ActantMessageModel)
        .where(
            ActantMessageModel.message_id == message_id,
            ActantMessageModel.position.is_(None),
        )
        .values(position=MESSAGE_POSITION.next_value(), run_id=run_id, turn_id=turn_id)
    )


async def _add_calls(
    session: AsyncSession, answer: Message, tool_calls: Sequence[ToolCallRecord]
) -> StoredTurn:
    """Add the answer's calls. An id that names another call is replaced by one that does
    not: some providers count from zero in every reply."""
    records = [await _add_call(session, call) for call in tool_calls]
    asked = [
        replace(call, id=record.id)
        for call, record in zip(answer.tool_calls or [], records, strict=True)
    ]
    return StoredTurn(replace(answer, tool_calls=asked) if asked else answer, records)


async def _add_call(session: AsyncSession, call: ToolCallRecord) -> ToolCallRecord:
    C, row = ActantToolCallModel, tool_call_row(call)
    given = {column.key: getattr(row, column.key) for column in C.__table__.columns}
    values = {name: value for name, value in given.items() if value is not None}
    added = await session.scalar(
        insert(C).values(values).on_conflict_do_nothing().returning(C.tool_call_id)
    )
    return call if added else await _add_call(session, replace(call, id=new_id("call")))


def _add_message(
    session: AsyncSession, agent_id: str, thread_id: str, turn_id: str | None, message: Message
) -> ActantMessageModel:
    message_id = new_id("msg")
    row = ActantMessageModel(
        message_id=message_id,
        agent_id=agent_id,
        thread_id=thread_id,
        turn_id=turn_id,
        role=message.role,
        input_tokens=message.input_tokens,
        output_tokens=message.output_tokens,
        cache_read_tokens=message.cache_read_tokens,
        cache_write_tokens=message.cache_write_tokens,
        kind=message.kind,
        tag=message.tag,
    )
    session.add(row)
    for index, part in enumerate(message_to_parts(message)):
        session.add(message_part_row(message_id, index, part))
    return row


async def _add_tool_result(
    session: AsyncSession,
    agent_id: str,
    thread_id: str,
    turn_id: str,
    tool_call_id: str,
    name: str,
    result: object,
) -> str:
    """The id of the call's result message, added unless the held thread has it."""
    stored = await session.scalar(
        select(ActantMessageModel.message_id)
        .join(ActantMessagePartModel)
        .where(
            ActantMessageModel.agent_id == agent_id,
            ActantMessageModel.thread_id == thread_id,
            ActantMessagePartModel.kind == PartKind.TOOL_RESULT,
            ActantMessagePartModel.tool_call_id == tool_call_id,
        )
        .limit(1)
    )
    if stored is not None:
        return stored
    message_id = new_id("msg")
    session.add(
        ActantMessageModel(
            message_id=message_id,
            agent_id=agent_id,
            thread_id=thread_id,
            turn_id=turn_id,
            role="tool",
            tag=f"tool:{name}",
        )
    )
    session.add(tool_result_part_row(message_id, tool_call_id, name, result))
    await session.flush()
    return message_id


__all__ = [
    "SQLAlchemyMessageStore",
    "SQLAlchemyRunStore",
    "SQLAlchemyRuntimeStores",
    "SQLAlchemyThreadStore",
    "SQLAlchemyToolCallStore",
]
