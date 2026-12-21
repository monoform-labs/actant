"""Thread-bound operations. A due scan is advisory. Re-read under the thread lock."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Receipt:
    """An operation's current state and JSON payload within a single thread."""

    kind: str
    key: str
    data: dict[str, object]
    state: str = ""
    position: int = 0
    scope: str = ""
    ready_at: float | None = None


@dataclass(frozen=True, slots=True)
class Due:
    agent_id: str
    thread_id: str
    key: str
    ready_at: float | None = field(default=None, compare=False, repr=False)


class ReceiptStore(Protocol):
    """Available only for the owner of the active thread transaction."""

    async def get(self, kind: str, key: str) -> Receipt | None: ...

    async def put(self, receipt: Receipt) -> None: ...

    async def ordered(self, kind: str, *, state: str | None = None) -> list[Receipt]: ...


class _BatchReader(Protocol):
    async def __call__(self, kind: str, keys: Sequence[str]) -> dict[str, Receipt]: ...


async def read_many(store: ReceiptStore, kind: str, keys: Sequence[str]) -> dict[str, Receipt]:
    """Fetch existing rows. The caller's ordered input determines validation order."""
    batch: _BatchReader | None = getattr(store, "get_many", None)
    if batch is not None:
        return await batch(kind, keys)
    rows: dict[str, Receipt] = {}
    for key in dict.fromkeys(keys):
        row = await store.get(kind, key)
        if row is not None:
            rows[key] = row
    return rows


@runtime_checkable
class _PrefixReader(Protocol):
    async def ordered_through(self, kind: str, *, state: str, position: int) -> list[Receipt]: ...


async def read_prefix(
    store: ReceiptStore, kind: str, *, state: str, position: int
) -> list[Receipt]:
    if isinstance(store, _PrefixReader):
        return await store.ordered_through(kind, state=state, position=position)
    rows = await store.ordered(kind, state=state)
    return [row for row in rows if row.position <= position]


@runtime_checkable
class _BatchWriter(Protocol):
    async def replace_many(self, changes: Sequence[tuple[Receipt, Receipt]]) -> None: ...


async def replace_many(store: ReceiptStore, changes: Sequence[tuple[Receipt, Receipt]]) -> None:
    """Apply already verified changes in the writer that read the originals."""
    identities = {(old.kind, old.key) for old, _ in changes}
    if len(identities) != len(changes) or any(
        (old.kind, old.key, old.scope, old.position)
        != (new.kind, new.key, new.scope, new.position)
        for old, new in changes
    ):
        raise ValueError("batch updates must preserve distinct receipt identities")
    if isinstance(store, _BatchWriter):
        await store.replace_many(changes)
    else:
        for _, replacement in changes:
            await store.put(replacement)
