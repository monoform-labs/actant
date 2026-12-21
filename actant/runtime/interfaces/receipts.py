"""Thread-bound operations. A due scan is advisory. Re-read under the thread lock."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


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
