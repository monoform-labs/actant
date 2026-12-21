"""SQLAlchemy implementations of Actant's projection-store protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

from sqlalchemy import Text, ColumnElement, and_, func, literal, or_, select, tuple_, update
from sqlalchemy import Select, bindparam
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import joinedload, selectinload

from actant.infra.sessions import store_session
from actant.infra.blocks import Block, CompactionBlock
from actant.core import JSONObject, new_id
from actant.llm.messages import Message
from actant.runtime.summary_input import SummaryInput, select_rows
from actant.runtime.compaction import compaction_of
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread
from actant.runtime.stores.scope import Identity, Scope, require_call_owners
from actant.runtime.stores.postgres.bound import (
    BoundView,
    ProjectionOrder,
    ProjectionStore,
    lock_thread,
    lock_path,
)
from actant.runtime.session import message_to_parts, tool_result_content, tool_result_payload
from actant.runtime.stores.postgres.message_writes import (
    after_history,
    next_position,
    append_results,
)
from actant.runtime.stores.postgres.receipts import update_batch
from actant.runtime.stores.postgres.group import Group, message_order, read_receipt, run_order
from actant.runtime.stores.postgres.conversion import (
    message_from_header,
    message_part_row,
    run_from_row,
    set_thread_access,
    thread_from_row,
    tool_call_from_row,
    tool_result_values,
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
)
from actant.tools.calls import ToolCallRecord, ToolCallStatus


class SQLAlchemyThreadStore(ProjectionStore):
    async def get_or_create(self, agent_id: str, thread_id: str) -> AgentThread:
        async with self._session(write=True) as session:
            thread = await _get_thread(session, agent_id, thread_id)
            if thread is None:
                await self._lock_thread(session, agent_id, thread_id)
                thread = await _get_thread(session, agent_id, thread_id)
                assert thread is not None
            return thread_from_row(thread)

    async def get(self, agent_id: str, thread_id: str) -> AgentThread:
        async with self._session() as session:
            thread = await _get_thread(session, agent_id, thread_id)
            if thread is None:
                raise KeyError(thread_id)
            return thread_from_row(thread)

    async def update(self, thread: AgentThread) -> None:
        thread = replace(thread)
        async with self._session(write=True) as session:
            await self._lock_thread(session, thread.agent_id, thread.id)
            model = await _get_thread(session, thread.agent_id, thread.id)
            assert model is not None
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
        async with self._session() as session:
            rows = await session.scalars(
                select(ActantThreadModel).where(ActantThreadModel.parent_thread_id == thread_id)
            )
            return [thread_from_row(row) for row in rows]

    async def list_children_many(self, parents: Sequence[str]) -> list[AgentThread]:
        async with self._session() as session:
            keys = list(dict.fromkeys(parents))
            actors: list[AgentThread] = []
            for i in range(0, len(keys), 900):
                rows = await session.scalars(
                    select(ActantThreadModel)
                    .where(ActantThreadModel.parent_thread_id.in_(keys[i : i + 900]))
                    .execution_options(populate_existing=True)
                )
                actors.extend(thread_from_row(row) for row in rows)
            return actors

    async def list_named(self, thread_id: str) -> list[AgentThread]:
        async with self._session() as session:
            rows = await session.scalars(
                select(ActantThreadModel).where(ActantThreadModel.thread_id == thread_id)
            )
            return [thread_from_row(row) for row in rows]

    async def list_for_agent(self, agent_id: str) -> list[AgentThread]:
        async with self._session() as session:
            rows = await session.execute(
                select(ActantThreadModel)
                .where(ActantThreadModel.agent_id == agent_id)
                .order_by(ActantThreadModel.updated_at.desc())
            )
            return [thread_from_row(row) for row in rows.scalars().all()]


class SQLAlchemyRunStore(ProjectionStore):
    async def create(
        self, agent_id: str, thread_id: str, *, run_id: str, max_turns: int
    ) -> AgentRun:
        run = AgentRun(
            id=run_id, agent_id=agent_id, thread_id=thread_id, max_turns=max(1, max_turns)
        )
        async with self._session(write=True) as session:
            await self._lock_thread(session, agent_id, thread_id)
            await self._order.insert(
                session,
                "run",
                run_id,
                insert(ActantRunModel)
                .values(
                    # Positions order retained rows. Generations remain the durable owner.
                    position=after_history(ActantRunModel, agent_id, thread_id),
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
                .returning(ActantRunModel.run_id),
            )
            # A finalizer may be waiting on this lock. Read the winning row
            # before releasing it, including on an idempotent retry.
            return await self._read(session, run_id)

    async def get(self, run_id: str) -> AgentRun:
        async with self._session() as session:
            return await self._read(session, run_id)

    @staticmethod
    async def _read(session: AsyncSession, run_id: str) -> AgentRun:
        run = await session.get(ActantRunModel, run_id)
        if run is None:
            raise KeyError(run_id)
        return run_from_row(run)

    async def latest_id(self, agent_id: str, thread_id: str) -> str | None:
        async with self._session() as session:
            return await session.scalar(
                select(ActantRunModel.run_id)
                .where(ActantRunModel.agent_id == agent_id, ActantRunModel.thread_id == thread_id)
                .order_by(*run_order())
                .limit(1)
            )

    async def update(self, run: AgentRun) -> None:
        run = replace(run)
        async with self._session(write=True) as session:
            await self._lock_thread(session, run.agent_id, run.thread_id)
            model = await session.get(ActantRunModel, run.id)
            if model is None:
                raise KeyError(run.id)
            if (model.agent_id, model.thread_id) != (run.agent_id, run.thread_id):
                raise ValueError("run belongs to another thread")
            model.status = run.status.value
            model.turn_count = run.turn_count
            model.max_turns = run.max_turns
            model.stop_reason = run.stop_reason
            model.updated_at = datetime.now(UTC)

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        async with self._session() as session:
            rows = await session.execute(
                select(ActantRunModel)
                .where(
                    ActantRunModel.agent_id == agent_id,
                    ActantRunModel.thread_id == thread_id,
                )
                .order_by(*run_order())
            )
            return [run_from_row(row) for row in rows.scalars()]

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> None:
        # Idempotent: missing run = nothing to finalize. Temporal can
        # redeliver ``finalize_run`` after the row has been cleaned up
        # (test teardown, manual cleanup, retention policy); raising
        # KeyError would push the activity into endless retries.
        async with self._session(write=True) as session:
            identity = await self._lock_record(session, ActantRunModel, run_id)
            if identity is None:
                return
            model = await session.get(ActantRunModel, run_id)
            if model is None:
                return
            if (model.agent_id, model.thread_id) != identity:
                raise ValueError("run belongs to another thread")
            model.status = status.value
            model.stop_reason = stop_reason
            model.updated_at = datetime.now(UTC)


async def _visible_context(
    session: AsyncSession, agent_id: str, thread_id: str, *, compact: bool
) -> ColumnElement[bool]:
    m = ActantMessageModel
    thread = and_(m.agent_id == agent_id, m.thread_id == thread_id)
    if not compact:
        return and_(thread, m.kind == "message")
    latest = (
        (
            await session.execute(
                select(m)
                .options(joinedload(m.parts))
                .where(thread, m.kind == "compaction")
                .order_by(m.position.desc().nulls_last(), m.created_at.desc(), m.message_id.desc())
                .limit(1)
            )
        )
        .unique()
        .scalar_one_or_none()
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


class SQLAlchemyMessageStore(ProjectionStore):
    """Parts-based message persistence.

    Each ``append_*`` call writes one ``ActantMessageModel`` header
    plus N ``ActantMessagePartModel`` rows, decomposed via
    :func:`message_to_parts`. ``list_for_thread`` reads the headers
    with their parts eagerly loaded and assembles ``Message`` objects
    via :func:`parts_to_messages`. Multimodal content (text + asset
    blocks) round-trips through the part rows' ``content_blocks``
    JSONB column.
    """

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
        result = deepcopy(tool_result_payload(result))
        # The lookup and insert share the same lock as cancellation repair.
        async with self._session(write=True) as session:
            await self._lock_thread(session, agent_id, thread_id)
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
                    position=await next_position(session, agent_id, thread_id),
                    tag=f"tool:{name}",
                )
            )
            session.add(
                ActantMessagePartModel(
                    **tool_result_values(message_id, tool_call_id, name, result)
                )
            )
            message = Message(
                role="tool",
                id=message_id,
                tag=f"tool:{name}",
                content=tool_result_content(result),
                tool_call_id=tool_call_id,
                name=name,
            )
        return MessageRecord(message_id, agent_id, thread_id, message)

    async def append_tool_results(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        results: Sequence[tuple[str, str, object]],
    ) -> None:
        snapshot = [
            (key, name, deepcopy(tool_result_payload(result))) for key, name, result in results
        ]
        async with self._session(write=True) as session:
            await self._lock_thread(session, agent_id, thread_id)
            await append_results(session, agent_id, thread_id, turn_id, snapshot)

    async def referenced_calls(
        self, agent_id: str, thread_id: str, candidates: set[str]
    ) -> set[str]:
        async with self._session() as session:
            ids = await session.scalars(
                select(ActantMessagePartModel.tool_call_id)
                .join(ActantMessageModel)
                .where(
                    ActantMessageModel.agent_id == agent_id,
                    ActantMessageModel.thread_id == thread_id,
                    ActantMessagePartModel.tool_call_id.in_(candidates),
                )
                .distinct()
            )
            return {key for key in ids if key is not None}

    async def tool_result_ids(self, agent_id: str, thread_id: str) -> set[str]:
        async with self._session() as session:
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
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(ActantMessageModel)
                    .options(selectinload(ActantMessageModel.parts))
                    .where(
                        ActantMessageModel.agent_id == agent_id,
                        ActantMessageModel.thread_id == thread_id,
                    )
                    .order_by(*message_order())
                )
            ).all()
            return [message_from_header(row) for row in rows]

    async def list_for_turn(self, agent_id: str, thread_id: str, turn_id: str) -> list[Message]:
        M = ActantMessageModel
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(M)
                    .options(selectinload(M.parts))
                    .where(M.agent_id == agent_id, M.thread_id == thread_id, M.turn_id == turn_id)
                    .order_by(*message_order())
                )
            ).all()
            return [message_from_header(row) for row in rows]

    async def list_for_model(self, agent_id: str, thread_id: str) -> list[Message]:
        model = ActantMessageModel
        async with self._session() as session:
            visible = await _visible_context(session, agent_id, thread_id, compact=True)
            rows = await session.scalars(
                select(model)
                .options(selectinload(model.parts))
                .where(visible)
                .order_by(*message_order())
            )
            return [message_from_header(row) for row in rows]

    async def summary_input(
        self, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
    ) -> SummaryInput | None:
        m = ActantMessageModel
        thread = and_(m.agent_id == agent_id, m.thread_id == thread_id)
        async with self._session() as session:
            visible = await _visible_context(session, agent_id, thread_id, compact=True)
            query = (
                select(m.message_id, m.kind, m.tag, visible)
                .where(thread)
                .order_by(*message_order())
            )
            if not tags:
                # A legacy boundary can precede the latest marker.
                query = query.where(or_(visible, m.message_id == through))
            headers = await session.execute(query)
            selection = select_rows(
                ((key, kind, tag, bool(shown)) for key, kind, tag, shown in headers), through, tags
            )
            if selection is None:
                return None
            # Fetch in bounded chunks, then restore the order from this one header snapshot.
            found: dict[str, Message] = {}
            size = 500 if session.get_bind().dialect.name == "sqlite" else 5000
            for start in range(0, len(selection.kept), size):
                keys = selection.kept[start : start + size]
                messages = await session.scalars(
                    select(m)
                    .options(selectinload(m.parts))
                    .where(thread, m.message_id.in_(keys), m.kind == "message")
                )
                found.update((row.message_id, message_from_header(row)) for row in messages)
            if len(found) != len(selection.kept):
                return None
            return SummaryInput(selection, [found[key] for key in selection.kept])

    async def context_ids(self, agent_id: str, thread_id: str, *, compact: bool) -> list[str]:
        async with self._session() as session:
            visible = await _visible_context(session, agent_id, thread_id, compact=compact)
            return list(
                await session.scalars(
                    select(ActantMessageModel.message_id).where(visible).order_by(*message_order())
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
        message = deepcopy(message)
        tool_calls = tuple(deepcopy(tc) for tc in tool_calls)
        require_call_owners(agent_id, thread_id, turn_id, tool_calls)
        message_id = new_id("msg")
        message.id = message_id
        parts = message_to_parts(message)
        async with self._session(write=True) as session:
            await self._lock_thread(session, agent_id, thread_id)
            session.add(
                ActantMessageModel(
                    message_id=message_id,
                    agent_id=agent_id,
                    thread_id=thread_id,
                    turn_id=turn_id,
                    role=message.role,
                    position=await next_position(session, agent_id, thread_id),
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
            for tc in sorted(tool_calls, key=lambda call: call.id):
                if not await _insert_call(self._order, session, tc):
                    raise ValueError("tool call ID already in use")
        return MessageRecord(message_id, agent_id, thread_id, message)


async def _insert_call(order: ProjectionOrder, session: AsyncSession, tc: ToolCallRecord) -> bool:
    model = ActantToolCallModel
    statement = (
        insert(model)
        .values(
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
        .on_conflict_do_nothing(index_elements=[model.tool_call_id])
        .returning(model.tool_call_id)
    )
    return await order.insert(session, "tool", tc.id, statement)


class SQLAlchemyToolCallStore(ProjectionStore):
    async def save(self, tc: ToolCallRecord) -> None:
        if not await self.insert_if_absent(tc):
            raise ValueError("tool call ID already in use")

    async def insert_if_absent(self, tc: ToolCallRecord) -> bool:
        tc = deepcopy(tc)
        async with self._session(write=True) as session:
            await self._lock_thread(session, tc.agent_id, tc.thread_id)
            return await _insert_call(self._order, session, tc)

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
            values["result"] = deepcopy(result)
        if prompt is not None:
            values["prompt"] = prompt
        if wait_request is not None:
            values["wait_request"] = deepcopy(wait_request)
        async with self._session(write=True) as session:
            owner = await self._lock_record(session, ActantToolCallModel, tc_id)
            if owner is None:
                raise KeyError(tc_id)
            outcome = await session.execute(
                update(ActantToolCallModel)
                .where(
                    ActantToolCallModel.tool_call_id == tc_id,
                    ActantToolCallModel.agent_id == owner[0],
                    ActantToolCallModel.thread_id == owner[1],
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
        result = deepcopy(result)
        async with self._session(write=True) as session:
            owner = await self._lock_record(session, ActantToolCallModel, tc_id)
            if owner is None:
                return False
            outcome = await session.execute(
                update(ActantToolCallModel)
                .where(
                    ActantToolCallModel.tool_call_id == tc_id,
                    ActantToolCallModel.agent_id == owner[0],
                    ActantToolCallModel.thread_id == owner[1],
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
        async with self._session() as session:
            tc = await session.get(ActantToolCallModel, tc_id)
            if tc is None:
                raise KeyError(tc_id)
            return tool_call_from_row(tc)

    async def get_group(self, group_id: str) -> list[ToolCallRecord]:
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(ActantToolCallModel)
                    .where(ActantToolCallModel.group_id == group_id)
                    .order_by(ActantToolCallModel.tool_call_id)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]

    async def get_for_publication(
        self, agent_id: str, thread_id: str, run_id: str, turn_id: str, group_id: str
    ) -> list[ToolCallRecord]:
        async with self._session() as session:
            call = ActantToolCallModel
            rows = await session.scalars(
                select(call)
                .where(
                    call.agent_id == agent_id,
                    call.thread_id == thread_id,
                    call.run_id == run_id,
                    call.turn_id == turn_id,
                    call.group_id == group_id,
                )
                .execution_options(populate_existing=True)
            )
            return [tool_call_from_row(row) for row in rows]

    async def get_by_run(self, run_id: str) -> list[ToolCallRecord]:
        async with self._session() as session:
            rows = (
                await session.scalars(
                    select(ActantToolCallModel)
                    .where(ActantToolCallModel.run_id == run_id)
                    .order_by(ActantToolCallModel.created_at)
                )
            ).all()
            return [tool_call_from_row(row) for row in rows]

    async def get_open_for_thread(self, agent_id: str, thread_id: str) -> list[ToolCallRecord]:
        async with self._session() as session:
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


def _parent_conflict() -> Select[tuple[bool]]:
    """Build the statement once. Every execution supplies its own scope and evidence."""
    inbox = ActantReceiptModel
    owner = (inbox.agent_id == bindparam("agent"), inbox.thread_id == bindparam("thread"))
    waiting = (
        select(inbox.key, inbox.position)
        .where(
            *owner,
            inbox.kind == "inbox",
            inbox.state == bindparam("pending_state"),
            inbox.key != bindparam("current_key"),
        )
        .cte("waiting")
    )
    # JSONB equality considers 1 and 1.0 equal. The strict generation decoder
    # distinguishes them, so compare the canonical PostgreSQL output bytewise.
    expected = bindparam("canonical", type_=JSONB).cast(Text).collate("C")
    # Compare sets instead of joining two ranges. A cold planner can
    # otherwise choose a nested scan of every parent for each input.
    keys = select(func.array_agg(waiting.c.key)).scalar_subquery().cast(ARRAY(Text))
    matches = select(inbox.key, inbox.position).where(
        *owner,
        inbox.kind == bindparam("parent_kind"),
        inbox.key == keys.any_(),
        inbox.data.cast(Text) == expected,
    )
    return select(select(waiting).except_(matches).exists())


_PARENT_CONFLICT = _parent_conflict()


class _Receipts:
    def __init__(self, view: BoundView) -> None:
        self._view = view
        self.agent_id, self.thread_id = view.key

    async def get(self, kind: str, key: str) -> Receipt | None:
        async with self._view.use() as session:
            row = await session.get(
                ActantReceiptModel,
                (self.agent_id, self.thread_id, kind, key),
                populate_existing=True,
            )
            return read_receipt(row) if row is not None else None

    async def queued_parents_match(self, link: Receipt, *, state: str) -> bool:
        """Prove canonical links agree without loading the queued message bodies."""
        async with self._view.use() as session:
            if session.get_bind().dialect.name != "postgresql":
                return False
            values = {
                "agent": self.agent_id,
                "thread": self.thread_id,
                "pending_state": state,
                "current_key": link.key,
                "parent_kind": link.kind,
                "canonical": link.data,
            }
            return await session.scalar(_PARENT_CONFLICT, values) is False

    async def get_many(self, kind: str, keys: Sequence[str]) -> dict[str, Receipt]:
        async with self._view.use() as session:
            m = ActantReceiptModel
            requested = list(dict.fromkeys(keys))
            found: dict[str, Receipt] = {}
            # Leave room for the scope predicates on drivers with a 999-bind limit.
            for start in range(0, len(requested), 900):
                rows = await session.scalars(
                    select(m)
                    .where(
                        m.agent_id == self.agent_id,
                        m.thread_id == self.thread_id,
                        m.kind == kind,
                        m.key.in_(requested[start : start + 900]),
                    )
                    .execution_options(populate_existing=True)
                )
                found.update((row.key, read_receipt(row)) for row in rows)
            return found

    async def put(self, receipt: Receipt) -> None:
        async with self._view.use(write=True) as session:
            receipt = deepcopy(receipt)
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
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=["agent_id", "thread_id", "kind", "key"], set_=fields
                )
            )

    async def replace_many(self, changes: Sequence[tuple[Receipt, Receipt]]) -> None:
        async with self._view.use(write=True) as session:
            if session.get_bind().dialect.name == "postgresql":
                await update_batch(session, self._view.key, changes)
            else:
                for _, replacement in changes:
                    await self.put(replacement)

    async def ordered(self, kind: str, *, state: str | None = None) -> list[Receipt]:
        return await self._ordered(kind, state=state, through=None)

    async def ordered_through(self, kind: str, *, state: str, position: int) -> list[Receipt]:
        return await self._ordered(kind, state=state, through=position)

    async def _ordered(
        self, kind: str, *, state: str | None, through: int | None
    ) -> list[Receipt]:
        async with self._view.use() as session:
            m = ActantReceiptModel
            statement = select(m).where(
                m.agent_id == self.agent_id, m.thread_id == self.thread_id, m.kind == kind
            )
            if state is not None:
                statement = statement.where(m.state == state)
            if through is not None:
                statement = statement.where(m.position <= through)
            rows = await session.scalars(
                statement.order_by(m.position, m.key).execution_options(populate_existing=True)
            )
            return [read_receipt(row) for row in rows]


class SQLAlchemyRuntimeStores:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.sandboxes = SQLAlchemySandboxStore(session_factory)
        self._order = ProjectionOrder()
        self.threads = SQLAlchemyThreadStore(session_factory, order=self._order)
        self.runs = SQLAlchemyRunStore(session_factory, order=self._order)
        self.messages = SQLAlchemyMessageStore(session_factory, order=self._order)
        self.tool_calls = SQLAlchemyToolCallStore(session_factory, order=self._order)

    async def due_receipts(self, kind: str, scope: str, *, before: float, limit: int) -> list[Due]:
        return await self.due_outside(kind, scope, before=before, limit=limit, excluded=())

    async def due_outside(
        self, kind: str, scope: str, *, before: float, limit: int, excluded: Sequence[Identity]
    ) -> list[Due]:
        m = ActantReceiptModel
        statement = select(m.agent_id, m.thread_id, m.key, m.ready_at).where(
            m.kind == kind, m.scope == scope, m.ready_at <= before
        )
        if excluded:
            statement = statement.where(tuple_(m.agent_id, m.thread_id).not_in(excluded))
        async with store_session(self.threads.session_factory) as session:
            rows = await session.execute(
                statement.order_by(m.ready_at, m.agent_id, m.thread_id, m.key).limit(max(limit, 0))
            )
            return [Due(a, t, key, due) for a, t, key, due in rows]

    @asynccontextmanager
    async def thread_transaction(
        self, agent_id: str, thread_id: str
    ) -> AsyncIterator[LockedThread]:
        key = (agent_id, thread_id)
        async with self.thread_transactions([key]) as locked:
            yield locked[key]

    def thread_transactions(
        self, identities: Sequence[Identity]
    ) -> AbstractAsyncContextManager[dict[Identity, LockedThread]]:
        return self._transactions(identities, path=False)

    def path_transactions(
        self, identities: Sequence[Identity]
    ) -> AbstractAsyncContextManager[dict[Identity, LockedThread]]:
        return self._transactions(identities, path=True)

    @asynccontextmanager
    async def _transactions(
        self, identities: Sequence[tuple[str, str]], *, path: bool
    ) -> AsyncIterator[dict[tuple[str, str], LockedThread]]:
        keys = sorted(set(identities))
        async with (
            store_session(self.threads.session_factory, write=True) as session,
            self._order.group(session, keys),
        ):
            locked = {}
            connection = await session.connection()
            original = connection.get_transaction()
            if original is None:
                raise RuntimeError("missing outer transaction")
            scope = Scope(lambda: session.is_active and original.is_active)
            factory = self.threads.session_factory
            group = Group(BoundView(session, keys[0], scope, self._order), keys) if keys else None
            batched = path and session.get_bind().dialect.name == "postgresql"
            if batched and not await lock_path(session, keys):
                # An earlier observation no longer identifies a complete path.
                yield {}
                return
            for agent_id, thread_id in keys:
                if not batched:
                    await lock_thread(session, agent_id, thread_id)
                view = BoundView(session, (agent_id, thread_id), scope, self._order)
                locked[view.key] = LockedThread(
                    agent_id,
                    thread_id,
                    SQLAlchemyThreadStore(factory, view=view),
                    SQLAlchemyRunStore(factory, view=view),
                    SQLAlchemyMessageStore(factory, view=view),
                    SQLAlchemyToolCallStore(factory, view=view),
                    _Receipts(view),
                    group,
                )
            try:
                yield locked
                scope.check()
            finally:
                scope.close()


async def _get_thread(
    session: AsyncSession, agent_id: str, thread_id: str
) -> ActantThreadModel | None:
    return await session.get(
        ActantThreadModel,
        {"agent_id": agent_id, "thread_id": thread_id},
    )


__all__ = [
    "SQLAlchemyMessageStore",
    "SQLAlchemyRunStore",
    "SQLAlchemyRuntimeStores",
    "SQLAlchemyThreadStore",
    "SQLAlchemyToolCallStore",
]
