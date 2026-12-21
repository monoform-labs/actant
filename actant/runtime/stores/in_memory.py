"""In-memory stores for tests and local demos.

Transaction-scoped overlays keep receipts and projections consistent.
"""

from __future__ import annotations

import asyncio
from collections import ChainMap
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Collection,
    Iterator,
    MutableMapping,
    Sequence,
)
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import count

from actant.infra.blocks import BLOCKS, Block, CompactionBlock
from actant.core import JSONObject
from actant.llm.messages import Message
from actant.runtime.summary_input import SummaryInput, from_messages
from actant.runtime.compaction import compaction_of
from actant.runtime.interfaces.receipts import Due, Receipt
from actant.runtime.interfaces.stores import LockedThread, RunIdReserved
from actant.runtime.stores.scope import Identity, LockOrder, Scope, require_call_owners
from actant.runtime.session import referenced_call_ids, tool_result_content, tool_result_payload
from actant.runtime.types.threads import (
    AgentRun,
    AgentThread,
    MessageRecord,
    RunStatus,
)
from actant.infra.sandbox.store import InMemorySandboxStore
from actant.tools.calls import ToolCallRecord, ToolCallStatus


@contextmanager
def _write(scope: Scope | None) -> Iterator[None]:
    if scope is not None:
        scope.check()
    try:
        yield
    except RunIdReserved:
        # A pre-write reservation refusal is an expected start-run conflict.
        raise
    except BaseException:
        if scope is not None:
            scope.close()
        raise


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

    @asynccontextmanager
    async def _lock(self, agent_id: str, thread_id: str) -> AsyncIterator[None]:
        key = agent_id, thread_id
        with _write(self._scope):
            if self._locked is not None and self._locked != key:
                raise ValueError("cannot write another thread inside a thread transaction")
            self._order.check(key)
            async with self._locks.setdefault(key, asyncio.Lock()):
                yield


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
        thread = replace(thread)
        async with self._lock(thread.agent_id, thread.id):
            self._threads[(thread.agent_id, thread.id)] = thread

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
        run = replace(run)
        async with self._lock(run.agent_id, run.thread_id):
            original = self._runs[run.id]
            if (original.agent_id, original.thread_id) != (run.agent_id, run.thread_id):
                raise ValueError("run belongs to another thread")
            self._runs[run.id] = run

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
        tc = deepcopy(tc)
        async with self._lock(tc.agent_id, tc.thread_id):
            return self._insert({tc.id: tc})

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
        wait_request = deepcopy(wait_request)
        result = deepcopy(result)
        with _write(self._scope):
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
                tc.result = result
            if prompt is not None:
                tc.prompt = prompt
            if wait_request is not None:
                tc.wait_request = wait_request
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
        result = deepcopy(result)
        previous = self._records.get(tc_id)
        if previous is None:
            return False
        async with self._lock(previous.agent_id, previous.thread_id):
            tc = self._records[tc_id]
            if tc.status is not ToolCallStatus.WAITING:
                return False
            self._records[tc_id] = replace(tc, status=status, result=result)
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
        self._messages: MutableMapping[Identity, list[Message]] = {}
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
        message = deepcopy(message)
        tool_calls = tuple(deepcopy(tc) for tc in tool_calls)
        require_call_owners(agent_id, thread_id, turn_id, tool_calls)
        calls = {tc.id: tc for tc in tool_calls}
        async with self._lock(agent_id, thread_id):
            if len(calls) != len(tool_calls):
                raise ValueError("tool call ID already in use")
            return self._append_locked(agent_id, thread_id, message, turn_id, calls=calls)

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
        async with self._lock(agent_id, thread_id):
            rows = self._messages.get((agent_id, thread_id), [])
            for message in rows:
                if message.role == "tool" and message.tool_call_id == tool_call_id:
                    assert message.id is not None
                    return MessageRecord(message.id, agent_id, thread_id, deepcopy(message))
            return self._append_locked(
                agent_id,
                thread_id,
                Message(
                    role="tool",
                    content=tool_result_content(result),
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

    async def list_with_turns(
        self, agent_id: str, thread_id: str
    ) -> list[tuple[Message, str | None]]:
        """Return a detached transcript with the turn IDs stored alongside each message."""
        self._check()
        return [
            (deepcopy(row), self._turns.get(row.id) if row.id is not None else None)
            for row in self._messages.get((agent_id, thread_id), [])
        ]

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

    async def summary_input(
        self, agent_id: str, thread_id: str, through: str, tags: Sequence[str]
    ) -> SummaryInput | None:
        self._check()
        result = from_messages(
            self._messages.get((agent_id, thread_id), []),
            self._model_rows(agent_id, thread_id),
            through,
            tags,
        )
        if result is None:
            return None
        return SummaryInput(result.selection, deepcopy(result.messages))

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
        message = deepcopy(message)
        async with self._lock(agent_id, thread_id):
            return self._append_locked(agent_id, thread_id, message, turn_id)

    def _append_locked(
        self,
        agent_id: str,
        thread_id: str,
        message: Message,
        turn_id: str | None = None,
        *,
        calls: dict[str, ToolCallRecord] | None = None,
    ) -> MessageRecord:
        message.id = f"msg_{next(self._ids)}"
        # Finish all copies before publishing any part of a direct write.
        stored = deepcopy(message)
        if calls:
            if self._tool_call_store is None:
                raise RuntimeError("use InMemoryRuntimeStores for atomic call batches")
            if not self._tool_call_store._insert(calls):
                raise ValueError("tool call ID already in use")
        if turn_id is not None:
            self._turns[message.id] = turn_id
        self._messages.setdefault((agent_id, thread_id), []).append(stored)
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
        # Stage independent snapshots before publishing to the unbounded queues.
        history = deepcopy(event)
        deliveries = [(queue, deepcopy(history)) for queue in self._subscribers.get(channel, [])]
        self.events.setdefault(channel, []).append(history)
        for queue, snapshot in deliveries:
            queue.put_nowait(snapshot)

    async def subscribe(self, channel: str) -> AsyncGenerator[JSONObject, None]:
        queue: asyncio.Queue[JSONObject] = asyncio.Queue()
        self._subscribers.setdefault(channel, []).append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            subscribers = self._subscribers[channel]
            subscribers.remove(queue)
            if not subscribers:
                del self._subscribers[channel]


@dataclass
class _Receipts:
    rows: MutableMapping[tuple[str, str], Receipt]
    scope: Scope

    async def get(self, kind: str, key: str) -> Receipt | None:
        self.scope.check()
        return deepcopy(self.rows.get((kind, key)))

    async def get_many(self, kind: str, keys: Sequence[str]) -> dict[str, Receipt]:
        self.scope.check()
        return {
            key: deepcopy(row)
            for key in dict.fromkeys(keys)
            if (row := self.rows.get((kind, key))) is not None
        }

    async def put(self, receipt: Receipt) -> None:
        with _write(self.scope):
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
        return await self.due_outside(kind, scope, before=before, limit=limit, excluded=())

    async def due_outside(
        self, kind: str, scope: str, *, before: float, limit: int, excluded: Sequence[Identity]
    ) -> list[Due]:
        omit = set(excluded)
        rows = sorted(
            (r.ready_at, a, t, r.key)
            for (a, t), values in self._receipts.items()
            if (a, t) not in omit
            for r in values.values()
            if r.kind == kind
            and r.scope == scope
            and r.ready_at is not None
            and r.ready_at <= before
        )
        return [Due(a, t, k, due) for due, a, t, k in rows[: max(0, limit)]]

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
        keys = sorted(set(identities))
        async with self._order.hold(keys), AsyncExitStack() as stack:
            for key in keys:
                await stack.enter_async_context(self._locks.setdefault(key, asyncio.Lock()))
            group = _Group(self)
            try:
                yield {key: group.view(key) for key in keys}
                group.scope.check()
                group.commit()
            finally:
                group.close()

    @asynccontextmanager
    async def thread_transaction(
        self, agent_id: str, thread_id: str
    ) -> AsyncIterator[LockedThread]:
        key = (agent_id, thread_id)
        async with self.thread_transactions([key]) as locked:
            yield locked[key]


class _Group:
    """One private set of changes, with a distinct write authority per locked key."""

    def __init__(self, stores: InMemoryRuntimeStores) -> None:
        self.stores = stores
        self.scope = Scope()
        self.identity = object()
        self.threads = ChainMap[Identity, AgentThread]({}, stores.threads._threads)
        self.messages = ChainMap[Identity, list[Message]]({}, stores.messages._messages)
        self.turns = ChainMap[str, str]({}, stores.messages._turns)
        self.runs = ChainMap[str, AgentRun]({}, stores.runs._runs)
        self.calls = ChainMap[str, ToolCallRecord]({}, stores.tool_calls._records)
        self.receipts: dict[Identity, ChainMap[tuple[str, str], Receipt]] = {}
        self.run_ids = stores.runs._ids.stage()
        self.call_ids = stores.tool_calls._ids.stage()

    def view(self, key: Identity) -> LockedThread:
        agent, thread = key
        self.threads[key] = self.threads.get(key, AgentThread(id=thread, agent_id=agent))
        self.messages[key] = list(self.messages.get(key, []))
        self.receipts[key] = ChainMap({}, self.stores._receipts.get(key, {}))
        threads = InMemoryThreadStore()
        runs = InMemoryRunStore()
        messages = InMemoryMessageStore()
        calls = InMemoryToolCallStore()
        for writer in (threads, runs, messages, calls):
            writer._scope = self.scope
            writer._locked = key
        threads._threads = self.threads
        runs._runs, runs._ids = self.runs, self.run_ids
        calls._records, calls._ids = self.calls, self.call_ids
        messages._messages, messages._turns = self.messages, self.turns
        messages._ids = self.stores.messages._ids
        messages._tool_call_store = calls
        return LockedThread(
            agent,
            thread,
            threads,
            runs,
            messages,
            calls,
            _Receipts(self.receipts[key], self.scope),
            self.identity,
        )

    def commit(self) -> None:
        # No suspension or callback between publishing the individual projections.
        self.stores.threads._threads.update(self.threads.maps[0])
        self.stores.messages._messages.update(self.messages.maps[0])
        self.stores.messages._turns.update(self.turns.maps[0])
        self.stores.runs._runs.update(self.runs.maps[0])
        self.stores.tool_calls._records.update(self.calls.maps[0])
        for key, rows in self.receipts.items():
            self.stores._receipts.setdefault(key, {}).update(rows.maps[0])

    def close(self) -> None:
        self.scope.close()
        self.run_ids.release()
        self.call_ids.release()
