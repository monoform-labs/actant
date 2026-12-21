"""In-memory stores for tests and local demos.

Transaction-scoped overlays keep receipts and projections consistent.
"""

from __future__ import annotations

import asyncio
import json
from collections import ChainMap
from collections.abc import AsyncIterator, Collection, MutableMapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import count

from actant.infra.blocks import BLOCKS, Block, CompactionBlock
from actant.core import JSONObject
from actant.llm.messages import Message
from actant.runtime.compaction import compaction_of
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread, RunIdReserved
from actant.runtime.stores.scope import LockOrder, Scope, require_call_owners
from actant.runtime.session import referenced_call_ids, tool_result_blocks
from actant.runtime.types.threads import (
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
)
from actant.infra.sandbox.store import InMemorySandboxStore
from actant.tools.calls import ToolCallRecord, ToolCallStatus


class _Writer:
    """Direct writes share the runtime's locks. A staged store has its own private locks."""

    def __init__(self) -> None:
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._scope: Scope | None = None
        self._order = LockOrder()
        self._locked: tuple[str, str] | None = None

    def _check(self) -> None:
        if self._scope is not None:
            self._scope.check()

    def _lock(self, agent_id: str, thread_id: str) -> asyncio.Lock:
        self._check()
        if self._locked is not None and self._locked != (agent_id, thread_id):
            raise ValueError("cannot write another thread inside a thread transaction")
        self._order.check((agent_id, thread_id))
        return self._locks.setdefault((agent_id, thread_id), asyncio.Lock())


class InMemoryThreadStore(_Writer):
    """In-memory ``ThreadStore`` that snapshots on read/write so callers
    can't mutate the store's record by mutating a returned thread.
    """

    def __init__(self) -> None:
        super().__init__()
        self._threads: MutableMapping[tuple[str, str], AgentThread] = {}

    async def get_or_create(self, agent_id: str, thread_id: str) -> AgentThread:
        self._check()
        key = (agent_id, thread_id)
        thread = self._threads.get(key)
        if thread is None:
            async with self._lock(agent_id, thread_id):
                thread = self._threads.setdefault(
                    key, AgentThread(id=thread_id, agent_id=agent_id)
                )
        return replace(thread)

    async def get(self, agent_id: str, thread_id: str) -> AgentThread:
        self._check()
        return replace(self._threads[(agent_id, thread_id)])

    async def update(self, thread: AgentThread) -> None:
        async with self._lock(thread.agent_id, thread.id):
            self._threads[(thread.agent_id, thread.id)] = replace(thread)

    async def list_children(self, thread_id: str) -> list[AgentThread]:
        self._check()
        return [
            replace(thread)
            for thread in self._threads.values()
            if thread.parent_thread_id == thread_id
        ]

    async def list_for_agent(self, agent_id: str) -> list[AgentThread]:
        self._check()
        return [replace(t) for (a, _id), t in self._threads.items() if a == agent_id]

    async def list_named(self, thread_id: str) -> list[AgentThread]:
        self._check()
        return [replace(t) for t in self._threads.values() if t.id == thread_id]


@dataclass
class _Reservations:
    """A staged ID is exclusive across threads but its row stays private."""

    pending: set[str] = field(default_factory=set)
    ours: set[str] | None = None

    def stage(self) -> _Reservations:
        return _Reservations(self.pending, set())

    def acquire(self, keys: Collection[str]) -> bool:
        if not self.pending.isdisjoint(keys):
            return False
        if self.ours is not None:
            self.pending.update(keys)
            self.ours.update(keys)
        return True

    def release(self) -> None:
        if self.ours:
            self.pending.difference_update(self.ours)


class InMemoryRunStore(_Writer):
    def __init__(self) -> None:
        super().__init__()
        self._runs: MutableMapping[str, AgentRun] = {}
        self._ids = _Reservations()

    async def create(
        self,
        agent_id: str,
        thread_id: str,
        *,
        run_id: str,
        max_turns: int,
    ) -> AgentRun:
        run = AgentRun(
            id=run_id,
            agent_id=agent_id,
            thread_id=thread_id,
            max_turns=max(1, max_turns),
        )
        async with self._lock(agent_id, thread_id):
            if run_id not in self._runs and not self._ids.acquire([run_id]):
                raise RunIdReserved("run ID is reserved by a different thread")
            return replace(self._runs.setdefault(run_id, run))

    async def get(self, run_id: str) -> AgentRun:
        self._check()
        return replace(self._runs[run_id])

    async def latest_id(self, agent_id: str, thread_id: str) -> str | None:
        # ChainMap overlays retain the insertion order of the underlying keys.
        self._check()
        for key in reversed(list(self._runs)):
            run = self._runs[key]
            if (run.agent_id, run.thread_id) == (agent_id, thread_id):
                return key
        return None

    async def update(self, run: AgentRun) -> None:
        async with self._lock(run.agent_id, run.thread_id):
            original = self._runs[run.id]
            if (original.agent_id, original.thread_id) != (run.agent_id, run.thread_id):
                raise ValueError("run belongs to another thread")
            self._runs[run.id] = replace(run)

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[AgentRun]:
        self._check()
        runs = [
            r for r in self._runs.values() if (r.agent_id, r.thread_id) == (agent_id, thread_id)
        ]
        return [replace(run) for run in reversed(runs)]

    async def finish(
        self, run_id: str, status: RunStatus, *, stop_reason: str | None = None
    ) -> None:
        # Idempotent: missing run = nothing to finalize. See
        # SQLAlchemyRunStore.finish for rationale.
        self._check()
        run = self._runs.get(run_id)
        if run is None:
            return
        async with self._lock(run.agent_id, run.thread_id):
            self._runs[run_id] = replace(
                self._runs[run_id], status=status, stop_reason=stop_reason
            )


class InMemoryToolCallStore(_Writer):
    def __init__(self) -> None:
        super().__init__()
        self._records: MutableMapping[str, ToolCallRecord] = {}
        self._ids = _Reservations()

    async def save(self, tc: ToolCallRecord) -> None:
        if not await self.insert_if_absent(tc):
            raise ValueError("tool call ID already in use")

    async def insert_if_absent(self, tc: ToolCallRecord) -> bool:
        async with self._lock(tc.agent_id, tc.thread_id):
            return self._insert({tc.id: deepcopy(tc)})

    def _insert(self, calls: dict[str, ToolCallRecord]) -> bool:
        if any(key in self._records for key in calls) or not self._ids.acquire(calls):
            return False
        self._records.update(calls)
        return True

    async def update_status(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object = None,
        prompt: str | None = None,
        wait_request: JSONObject | None = None,
    ) -> bool:
        self._check()
        previous = self._records[tc_id]
        async with self._lock(previous.agent_id, previous.thread_id):
            tc = self._records[tc_id]
            if tc.status in {
                ToolCallStatus.COMPLETED,
                ToolCallStatus.BLOCKED,
                ToolCallStatus.FAILED,
            }:
                return False
            tc = replace(tc, status=status)
            if result is not None:
                tc.result = deepcopy(result)
            if prompt is not None:
                tc.prompt = prompt
            if wait_request is not None:
                tc.wait_request = deepcopy(wait_request)
            self._records[tc_id] = tc
            return True

    async def finish_waiting(
        self,
        tc_id: str,
        status: ToolCallStatus,
        *,
        result: object,
    ) -> bool:
        self._check()
        previous = self._records[tc_id]
        async with self._lock(previous.agent_id, previous.thread_id):
            tc = self._records[tc_id]
            if tc.status is not ToolCallStatus.WAITING:
                return False
            self._records[tc_id] = replace(tc, status=status, result=deepcopy(result))
            return True

    async def get(self, tc_id: str) -> ToolCallRecord:
        self._check()
        return deepcopy(self._records[tc_id])

    async def get_group(self, group_id: str) -> list[ToolCallRecord]:
        self._check()
        return [deepcopy(tc) for tc in self._records.values() if tc.group_id == group_id]

    async def get_by_run(self, run_id: str) -> list[ToolCallRecord]:
        self._check()
        return [deepcopy(tc) for tc in self._records.values() if tc.run_id == run_id]

    async def get_open_for_thread(self, agent_id: str, thread_id: str) -> list[ToolCallRecord]:
        self._check()
        open_states = {
            ToolCallStatus.REQUESTED,
            ToolCallStatus.RUNNING,
            ToolCallStatus.WAITING,
        }
        return [
            deepcopy(tc)
            for tc in self._records.values()
            if tc.agent_id == agent_id and tc.thread_id == thread_id and tc.status in open_states
        ]


class InMemoryMessageStore(_Writer):
    def __init__(self) -> None:
        super().__init__()
        self._messages: dict[tuple[str, str], list[Message]] = {}
        self._ids = count(1)
        self._tool_call_store: "InMemoryToolCallStore | None" = None
        self._turns: MutableMapping[str, str] = {}  # message id -> the turn that stored it

    async def append_user(
        self,
        agent_id: str,
        thread_id: str,
        content: str | list[Block],
        *,
        tag: str | None = None,
        turn_id: str | None = None,
    ) -> MessageRecord:
        if isinstance(content, list):
            user = Message(role="user", content=list(BLOCKS.validate_python(content)), tag=tag)
        else:
            user = Message(role="user", content=content, tag=tag)
        return await self._append(agent_id, thread_id, user, turn_id)

    async def append_compaction(
        self, agent_id: str, thread_id: str, block: CompactionBlock
    ) -> MessageRecord:
        row = Message(role="user", content=[block], kind="compaction")
        return await self._append(agent_id, thread_id, row)

    async def append_assistant(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        message: Message,
    ) -> MessageRecord:
        return await self._append(agent_id, thread_id, message, turn_id)

    async def append_assistant_with_tool_calls(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        message: Message,
        tool_calls: "Sequence[ToolCallRecord]",
    ) -> MessageRecord:
        require_call_owners(agent_id, thread_id, turn_id, tool_calls)
        calls = {tc.id: deepcopy(tc) for tc in tool_calls}
        async with self._lock(agent_id, thread_id):
            if len(calls) != len(tool_calls) or (
                self._tool_call_store is not None and not self._tool_call_store._insert(calls)
            ):
                raise ValueError("tool call ID already in use")
            return self._append_locked(agent_id, thread_id, message, turn_id)

    async def append_tool_result(
        self,
        agent_id: str,
        thread_id: str,
        turn_id: str,
        tool_call_id: str,
        name: str,
        result: object,
    ) -> MessageRecord:
        async with self._lock(agent_id, thread_id):
            rows = self._messages.get((agent_id, thread_id), [])
            for message in rows:
                if message.role == "tool" and message.tool_call_id == tool_call_id:
                    assert message.id is not None
                    return MessageRecord(message.id, agent_id, thread_id, deepcopy(message))
            blocks = tool_result_blocks(result)
            return self._append_locked(
                agent_id,
                thread_id,
                Message(
                    role="tool",
                    content=list(blocks) if blocks else _json_text(result),
                    tool_call_id=tool_call_id,
                    name=name,
                    tag=f"tool:{name}",
                ),
                turn_id,
            )

    async def referenced_calls(
        self, agent_id: str, thread_id: str, candidates: set[str]
    ) -> set[str]:
        self._check()
        return referenced_call_ids(self._messages.get((agent_id, thread_id), []), candidates)

    async def tool_result_ids(self, agent_id: str, thread_id: str) -> set[str]:
        self._check()
        return {
            m.tool_call_id
            for m in self._messages.get((agent_id, thread_id), [])
            if m.role == "tool" and m.tool_call_id is not None
        }

    async def list_for_thread(self, agent_id: str, thread_id: str) -> list[Message]:
        self._check()
        return deepcopy(self._messages.get((agent_id, thread_id), []))

    async def list_for_turn(self, agent_id: str, thread_id: str, turn_id: str) -> list[Message]:
        self._check()
        rows = self._messages.get((agent_id, thread_id), [])
        return [deepcopy(m) for m in rows if m.id is not None and self._turns.get(m.id) == turn_id]

    async def list_for_model(self, agent_id: str, thread_id: str) -> list[Message]:
        self._check()
        return deepcopy(self._model_rows(agent_id, thread_id))

    def _model_rows(self, agent_id: str, thread_id: str) -> list[Message]:
        rows = self._messages.get((agent_id, thread_id), [])
        start = max((i for i, m in enumerate(rows) if m.kind == "compaction"), default=None)
        if start is None:
            return rows
        block = compaction_of(rows[start])
        kept = block.kept if block is not None else []
        return [m for i, m in enumerate(rows) if i >= start or m.id in kept]

    async def context_ids(self, agent_id: str, thread_id: str, *, compact: bool) -> list[str]:
        self._check()
        rows = (
            self._model_rows(agent_id, thread_id)
            if compact
            else [m for m in self._messages.get((agent_id, thread_id), []) if m.kind == "message"]
        )
        ids = []
        for row in rows:
            assert row.id is not None
            ids.append(row.id)
        return ids

    async def _append(
        self, agent_id: str, thread_id: str, message: Message, turn_id: str | None = None
    ) -> MessageRecord:
        async with self._lock(agent_id, thread_id):
            return self._append_locked(agent_id, thread_id, message, turn_id)

    def _append_locked(
        self, agent_id: str, thread_id: str, message: Message, turn_id: str | None = None
    ) -> MessageRecord:
        message.id = f"msg_{next(self._ids)}"
        if turn_id is not None:
            self._turns[message.id] = turn_id
        self._messages.setdefault((agent_id, thread_id), []).append(deepcopy(message))
        return MessageRecord(
            id=message.id,
            agent_id=agent_id,
            thread_id=thread_id,
            message=message,
        )


class InMemoryEventPublisher:
    def __init__(self) -> None:
        self.events: dict[str, list[JSONObject]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[JSONObject]]] = {}

    async def publish(self, channel: str, event: JSONObject) -> None:
        self.events.setdefault(channel, []).append(event)
        for queue in self._subscribers.get(channel, []):
            await queue.put(event)

    async def subscribe(self, channel: str) -> AsyncIterator[JSONObject]:
        queue: asyncio.Queue[JSONObject] = asyncio.Queue()
        self._subscribers.setdefault(channel, []).append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers[channel].remove(queue)


@dataclass
class _Receipts:
    rows: MutableMapping[tuple[str, str], Receipt]
    scope: Scope

    async def get(self, kind: str, key: str) -> Receipt | None:
        self.scope.check()
        return deepcopy(self.rows.get((kind, key)))

    async def put(self, receipt: Receipt) -> None:
        self.scope.check()
        self.rows[receipt.kind, receipt.key] = deepcopy(receipt)

    async def ordered(self, kind: str, *, state: str | None = None) -> list[Receipt]:
        self.scope.check()
        rows = (
            deepcopy(r)
            for r in self.rows.values()
            if r.kind == kind and (state is None or state == r.state)
        )
        return sorted(rows, key=lambda r: (r.position, r.key))


@dataclass
class InMemoryRuntimeStores:
    threads: InMemoryThreadStore = field(default_factory=InMemoryThreadStore)
    runs: InMemoryRunStore = field(default_factory=InMemoryRunStore)
    messages: InMemoryMessageStore = field(default_factory=InMemoryMessageStore)
    tool_calls: InMemoryToolCallStore = field(default_factory=InMemoryToolCallStore)
    publisher: InMemoryEventPublisher = field(default_factory=InMemoryEventPublisher)
    sandboxes: InMemorySandboxStore = field(default_factory=InMemorySandboxStore)
    _locks: dict[tuple[str, str], asyncio.Lock] = field(default_factory=dict, init=False)
    _order: LockOrder = field(default_factory=LockOrder, init=False, repr=False)
    _receipts: dict[tuple[str, str], dict[tuple[str, str], Receipt]] = field(
        default_factory=dict, init=False
    )

    async def due_receipts(self, kind: str, scope: str, *, before: float, limit: int) -> list[Due]:
        rows = sorted(
            (r.ready_at, a, t, r.key)
            for (a, t), values in self._receipts.items()
            for r in values.values()
            if r.kind == kind
            and r.scope == scope
            and r.ready_at is not None
            and r.ready_at <= before
        )
        return [Due(a, t, k) for _, a, t, k in rows[: max(0, limit)]]

    def __post_init__(self) -> None:
        for writer in (self.threads, self.runs, self.messages, self.tool_calls):
            writer._locks = self._locks
            writer._order = self._order
        # Lets the message store fan tool-call writes into the
        # tool-call store inside ``append_assistant_with_tool_calls``.
        self.messages._tool_call_store = self.tool_calls

    @asynccontextmanager
    async def thread_transactions(
        self, identities: Sequence[tuple[str, str]]
    ) -> AsyncIterator[dict[tuple[str, str], LockedThread]]:
        group = object()
        async with AsyncExitStack() as stack:
            locked = {}
            for key in sorted(set(identities)):
                tx = await stack.enter_async_context(self.thread_transaction(*key))
                locked[key] = replace(tx, group=group)
            # The overlays below are published synchronously, with no suspension point.
            yield locked

    @asynccontextmanager
    async def thread_transaction(
        self, agent_id: str, thread_id: str
    ) -> AsyncIterator[LockedThread]:
        key = (agent_id, thread_id)
        async with self._order.hold([key]), self._locks.setdefault(key, asyncio.Lock()):
            # Stage writes until a clean exit. Records are replaced on update
            # so aborting drops the overlay without changing the originals.
            tx = InMemoryRuntimeStores()
            # Discovery includes committed candidates outside this writer's own key.
            tx.threads._threads = ChainMap({}, self.threads._threads)
            tx.threads._threads[key] = self.threads._threads.get(
                key, AgentThread(id=thread_id, agent_id=agent_id)
            )
            tx.messages._messages[key] = list(self.messages._messages.get(key, []))
            tx.messages._ids = self.messages._ids
            tx.messages._turns = turns = ChainMap({}, self.messages._turns)
            tx.runs._runs = runs = ChainMap({}, self.runs._runs)
            tx.tool_calls._records = calls = ChainMap({}, self.tool_calls._records)
            tx.runs._ids = self.runs._ids.stage()
            tx.tool_calls._ids = self.tool_calls._ids.stage()
            receipts = ChainMap({}, self._receipts.get(key, {}))
            scope = Scope()
            for writer in (tx.threads, tx.runs, tx.messages, tx.tool_calls):
                writer._scope = scope
                writer._locked = key
            try:
                yield LockedThread(
                    agent_id,
                    thread_id,
                    tx.threads,
                    tx.runs,
                    tx.messages,
                    tx.tool_calls,
                    _Receipts(receipts, scope),
                )
            finally:
                scope.close()
                tx.runs._ids.release()
                tx.tool_calls._ids.release()
            self._receipts.setdefault(key, {}).update(receipts.maps[0])
            self.threads._threads[key] = tx.threads._threads[key]
            self.messages._messages[key] = tx.messages._messages[key]
            self.messages._turns.update(turns.maps[0])
            self.runs._runs.update(runs.maps[0])
            self.tool_calls._records.update(calls.maps[0])


def _json_text(value: object) -> str:
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return json.dumps({"result": str(value)})
